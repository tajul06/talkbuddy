import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Mic,
  MicOff,
  MessageSquareText,
  Phone,
  PhoneOff,
  Plus,
  Search,
  Send,
  Settings,
  X,
} from 'lucide-react';
import {
  PERSONAS,
  ROOM_SOUNDS,
  STARTERS,
  type Persona,
  type RoomSoundId,
  type StarterId,
} from './config/personas';
import {
  ApiError,
  apiClient,
  fetchLlmModels,
  getExperimentsSettings,
  getPersonaPrompts,
  resetNsfwPromptOverride,
  saveExperimentsSettings,
  saveNsfwPromptOverride,
  setSttEngine,
  testLlmConnection,
  type ExperimentsSettings,
  type LlmTestResponse,
  type MemoryFact,
  type PastSession,
  type PromptBundle,
  type SttEngine,
} from './api/client';
import { VoiceCallSession, type AgentState } from './audio/voiceSocket';
import { AmbientRoomEngine, playVoicePreview } from './audio/ambientEngine';
import {
  AcousticThread,
  type VoiceVisualState,
} from './components/AcousticThread';

type NavTab = 'talk' | 'past' | 'memory';
type ThemeMode = 'dark' | 'light';
type VoicePace = 'unhurried' | 'natural' | 'brisk';
type SilencePatience = 'short' | 'normal' | 'patient';

interface TranscriptEntry {
  id: string;
  speaker: string;
  text: string;
}

interface PastCallView {
  sessionId: string;
  personaId: string;
  personaName: string;
  dateLabel: string;
  durationLabel: string;
  shortTopic: string;
  summary: string;
  transcript: TranscriptEntry[];
}

const DEFAULT_USER_ID = 'default_user';

const DEFAULT_EXPERIMENTS: ExperimentsSettings = {
  base_url: '',
  api_key: '',
  model: '',
  nsfw_enabled: false,
  nsfw_confirmed: false,
  nsfw_model_override: '',
  ephemeral_no_history: true,
  pause_memory_writes: true,
  stt_engine: 'whisper',
};

const ENDPOINT_PRESETS = [
  { id: 'ollama', label: 'Ollama', url: 'http://127.0.0.1:11434/v1' },
  { id: 'lmstudio', label: 'LM Studio', url: 'http://127.0.0.1:1234/v1' },
  { id: 'llamacpp', label: 'llama.cpp', url: 'http://127.0.0.1:8080/v1' },
  { id: 'custom', label: 'Custom', url: '' },
] as const;

function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  return trimmed.endsWith('/v1') ? trimmed : `${trimmed}/v1`;
}

function classifyHostPrivacy(urlValue: string): 'local' | 'external' | null {
  const trimmed = urlValue.trim();
  if (!trimmed) return null;
  try {
    const host = new URL(trimmed).hostname.toLowerCase();
    if (!host) return null;
    if (
      host === 'localhost' ||
      host === '127.0.0.1' ||
      host.startsWith('192.168.') ||
      host.startsWith('10.')
    ) {
      return 'local';
    }
    return 'external';
  } catch {
    return null;
  }
}

function extractErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    return err.message;
  }
  if (err instanceof Error) {
    const msg = err.message.toLowerCase();
    if (msg.includes('failed to fetch') || msg.includes('networkerror') || msg.includes('load failed')) {
      return 'Backend offline — start the FastAPI server on port 8000.';
    }
    return err.message || fallback;
  }
  return fallback;
}

function isConnectionErrorMessage(msg: string | null): boolean {
  if (!msg) return false;
  return (
    msg.startsWith('Backend offline') ||
    msg.startsWith('Request failed') ||
    msg.includes('502') ||
    msg.includes('503')
  );
}

function formatDateLabel(epochSeconds: number): string {
  if (!epochSeconds || Number.isNaN(epochSeconds)) return 'Recently';
  const nowMs = Date.now();
  const dateMs = epochSeconds * 1000;
  const diffSec = Math.max(0, (nowMs - dateMs) / 1000);

  if (diffSec < 60) return 'Just now';

  const d = new Date(dateMs);
  const now = new Date(nowMs);
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfDate = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const dayDiff = Math.round((startOfToday - startOfDate) / 86400000);

  if (dayDiff === 0) {
    return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  }
  if (dayDiff === 1) return 'Yesterday';
  if (dayDiff < 7) return `${dayDiff} days ago`;
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

function formatDurationLabel(seconds: number): string {
  if (!seconds || seconds < 60) {
    return `${Math.max(1, Math.round(seconds || 0))}s`;
  }
  return `${Math.max(1, Math.round(seconds / 60))}m`;
}

function mapPastSession(session: PastSession): PastCallView {
  const persona =
    PERSONAS.find((p) => p.id === session.persona_id) ||
    PERSONAS.find((p) => p.name.toLowerCase() === (session.persona_name || '').toLowerCase());
  const personaId = persona?.id || session.persona_id || 'maya';
  const personaName = session.persona_name || persona?.name || 'Maya';

  const transcript: TranscriptEntry[] = (session.transcript || []).map((msg, idx) => ({
    id: `${session.session_id}-${idx}`,
    speaker: msg.role === 'user' ? 'You' : personaName,
    text: msg.content,
  }));

  const userLines = transcript.filter((line) => line.speaker === 'You');
  const rawFallback =
    userLines.length > 0
      ? userLines[userLines.length - 1].text
      : `Conversation with ${personaName}`;
  const rawSummary = session.summary_text?.trim() || rawFallback;
  const summary = rawSummary.length > 96 ? `${rawSummary.slice(0, 96)}...` : rawSummary;

  let topicCandidate = '';
  const topicsField = session.topics?.topics;
  if (Array.isArray(topicsField) && typeof topicsField[0] === 'string') {
    topicCandidate = topicsField[0];
  } else if (session.topics) {
    for (const val of Object.values(session.topics)) {
      if (typeof val === 'string' && val.trim()) {
        topicCandidate = val.trim();
        break;
      }
      if (Array.isArray(val) && typeof val[0] === 'string' && val[0].trim()) {
        topicCandidate = val[0].trim();
        break;
      }
    }
  }

  const shortTopic = topicCandidate
    ? topicCandidate.slice(0, 28)
    : summary.length > 28
      ? `${summary.slice(0, 28)}...`
      : summary;

  return {
    sessionId: session.session_id,
    personaId,
    personaName,
    dateLabel: formatDateLabel(session.created_at),
    durationLabel: formatDurationLabel(session.duration_seconds),
    shortTopic,
    summary,
    transcript,
  };
}

// ============================================================================
// TINY ANIMATED HORIZONTAL LINE FOR 5-SECOND VOICE PREVIEW
// ============================================================================
function PreviewLine() {
  return (
    <span
      className="inline-block w-4 h-[1.5px] mr-2 align-middle overflow-hidden relative"
      style={{ backgroundColor: 'var(--border-hairline)' }}
      aria-hidden="true"
    >
      <span
        className="block h-full w-2 animate-preview-slide"
        style={{ backgroundColor: 'var(--accent)' }}
      />
    </span>
  );
}

// ============================================================================
// MAIN APPLICATION — TALK BUDDY
// ============================================================================
export default function App() {
  // Navigation & Appearance
  const [activeTab, setActiveTab] = useState<NavTab>('talk');
  const [theme, setTheme] = useState<ThemeMode>('dark');

  // Settings State
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [audioInputs, setAudioInputs] = useState<MediaDeviceInfo[]>([]);
  const [audioOutputs, setAudioOutputs] = useState<MediaDeviceInfo[]>([]);
  const [selectedMicId, setSelectedMicId] = useState('default');
  const [selectedSpeakerId, setSelectedSpeakerId] = useState('default');
  const [voicePace, setVoicePace] = useState<VoicePace>('natural');
  const [roomSound, setRoomSound] = useState<RoomSoundId>('silence');
  const [roomVolume, setRoomVolume] = useState(0.35);
  const [silencePatience, setSilencePatience] = useState<SilencePatience>('normal');
  const [autoDimBedside, setAutoDimBedside] = useState(false);
  const [allowBargeIn, setAllowBargeIn] = useState(true);
  const [rememberDetails, setRememberDetails] = useState(true);
  const [incognitoDefault, setIncognitoDefault] = useState(false);
  const [confirmClearHistory, setConfirmClearHistory] = useState(false);
  const [confirmWipeMemory, setConfirmWipeMemory] = useState(false);
  const [settingsError, setSettingsError] = useState<string | null>(null);

  // Experiments State
  const [experimentsOpen, setExperimentsOpen] = useState(false);
  const [experiments, setExperiments] = useState<ExperimentsSettings>(DEFAULT_EXPERIMENTS);
  const [experimentsError, setExperimentsError] = useState<string | null>(null);
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [testLoading, setTestLoading] = useState(false);
  const [testResult, setTestResult] = useState<LlmTestResponse | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [pendingNsfwConfirm, setPendingNsfwConfirm] = useState(false);
  const [promptEditorOpen, setPromptEditorOpen] = useState(false);
  const [promptPersonaId, setPromptPersonaId] = useState<string>(PERSONAS[0].id);
  const [promptBundle, setPromptBundle] = useState<PromptBundle | null>(null);
  const [promptDraft, setPromptDraft] = useState('');
  const [promptLoading, setPromptLoading] = useState(false);
  const [promptSaving, setPromptSaving] = useState(false);
  const [promptStatus, setPromptStatus] = useState<string | null>(null);
  const [sttSwitching, setSttSwitching] = useState(false);
  const [sttSwitchingTarget, setSttSwitchingTarget] = useState<SttEngine | null>(null);
  const [sttError, setSttError] = useState<string | null>(null);
  const [callSettingsDirty, setCallSettingsDirty] = useState(false);
  const baseUrlInputRef = useRef<HTMLInputElement | null>(null);

  // Collections & Backend Status
  const [pastCalls, setPastCalls] = useState<PastCallView[]>([]);
  const [callsLoading, setCallsLoading] = useState(true);
  const [callsLoaded, setCallsLoaded] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [expandedCallIds, setExpandedCallIds] = useState<Record<string, boolean>>({});

  const [memories, setMemories] = useState<MemoryFact[]>([]);
  const [memoriesLoading, setMemoriesLoading] = useState(true);
  const [newMemoryText, setNewMemoryText] = useState('');
  const [memorySubmitting, setMemorySubmitting] = useState(false);

  const [healthError, setHealthError] = useState<string | null>(null);
  const [dataError, setDataError] = useState<string | null>(null);
  const backendError = healthError || dataError;

  // Voice Preview
  const [previewingId, setPreviewingId] = useState<string | null>(null);
  const stopPreviewRef = useRef<(() => void) | null>(null);

  // Active Call
  const [inCall, setInCall] = useState(false);
  const [activePersona, setActivePersona] = useState<Persona>(PERSONAS[0]);
  const [voiceState, setVoiceState] = useState<VoiceVisualState>('idle');
  const [isMuted, setIsMuted] = useState(false);
  const [isDimmed, setIsDimmed] = useState(false);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [streamingReply, setStreamingReply] = useState('');
  const [noteInput, setNoteInput] = useState('');
  const [sendingNote, setSendingNote] = useState(false);
  const [callError, setCallError] = useState<string | null>(null);

  // Refs for stable access inside WebSocket callbacks & cleanup
  const voiceSessionRef = useRef<VoiceCallSession | null>(null);
  if (!voiceSessionRef.current) {
    voiceSessionRef.current = new VoiceCallSession();
  }
  const roomEngineRef = useRef<AmbientRoomEngine | null>(null);
  const transcriptEndRef = useRef<HTMLDivElement | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const activePersonaRef = useRef<Persona>(PERSONAS[0]);
  const isMutedRef = useRef(false);
  const inCallRef = useRef(false);
  const streamingReplyRef = useRef('');
  const refreshTimerRef = useRef<number | null>(null);
  const restartTimerRef = useRef<number | null>(null);
  const persistedExperimentsRef = useRef<ExperimentsSettings>(DEFAULT_EXPERIMENTS);
  const experimentsMutationSeqRef = useRef(0);
  const persistQueueRef = useRef<Promise<void>>(Promise.resolve());
  const promptRequestIdRef = useRef(0);
  const sttSwitchingRef = useRef(false);

  useEffect(() => {
    sttSwitchingRef.current = sttSwitching;
  }, [sttSwitching]);

  useEffect(() => {
    activePersonaRef.current = activePersona;
  }, [activePersona]);

  useEffect(() => {
    isMutedRef.current = isMuted;
  }, [isMuted]);

  useEffect(() => {
    inCallRef.current = inCall;
  }, [inCall]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', theme === 'dark');
  }, [theme]);

  // Time-aware greeting
  const greeting = useMemo(() => {
    const hr = new Date().getHours();
    if (hr >= 22 || hr < 5) return 'Up late?';
    if (hr >= 12 && hr < 17) return 'Quiet afternoon?';
    return 'Long day?';
  }, []);

  // Backend data loaders
  const checkHealth = useCallback(async () => {
    try {
      const health = await apiClient.getHealth();
      if (!health.llm_server_reachable) {
        setHealthError('Backend connected, but the local LLM server is unreachable.');
      } else {
        setHealthError(null);
      }
    } catch (err) {
      setHealthError(extractErrorMessage(err, 'Backend offline — start the FastAPI server on port 8000.'));
    }
  }, []);

  const loadPastCalls = useCallback(async () => {
    setCallsLoading(true);
    try {
      const sessions = await apiClient.listPastCalls(DEFAULT_USER_ID, 50);
      setPastCalls(sessions.map(mapPastSession));
      setCallsLoaded(true);
      setDataError(null);
      setHealthError((prev) => (isConnectionErrorMessage(prev) ? null : prev));
    } catch (err) {
      setDataError(extractErrorMessage(err, 'Failed to load past calls from backend.'));
    } finally {
      setCallsLoading(false);
    }
  }, []);

  const loadFacts = useCallback(async () => {
    setMemoriesLoading(true);
    try {
      const facts = await apiClient.listFacts(DEFAULT_USER_ID);
      setMemories(facts);
      setDataError(null);
      setHealthError((prev) => (isConnectionErrorMessage(prev) ? null : prev));
    } catch (err) {
      setDataError(extractErrorMessage(err, 'Failed to load memory facts from backend.'));
    } finally {
      setMemoriesLoading(false);
    }
  }, []);

  const refreshDashboardData = useCallback(async () => {
    await Promise.all([checkHealth(), loadPastCalls(), loadFacts()]);
  }, [checkHealth, loadPastCalls, loadFacts]);

  useEffect(() => {
    void refreshDashboardData();
  }, [refreshDashboardData]);

  useEffect(() => {
    if (inCall) return;
    if (activeTab === 'past') {
      void loadPastCalls();
    } else if (activeTab === 'memory') {
      void loadFacts();
    }
  }, [activeTab, inCall, loadPastCalls, loadFacts]);

  // Room Sound Engine lifecycle
  useEffect(() => {
    roomEngineRef.current = new AmbientRoomEngine();
    return () => {
      if (roomEngineRef.current) roomEngineRef.current.dispose();
    };
  }, []);

  useEffect(() => {
    if (roomEngineRef.current) roomEngineRef.current.setMode(roomSound);
  }, [roomSound]);

  useEffect(() => {
    if (roomEngineRef.current) roomEngineRef.current.setVolume(roomVolume);
  }, [roomVolume]);

  // Enumerate Audio Devices when Settings opens
  const loadAudioDevices = useCallback(async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
      const devices = await navigator.mediaDevices.enumerateDevices();
      setAudioInputs(devices.filter((d) => d.kind === 'audioinput'));
      setAudioOutputs(devices.filter((d) => d.kind === 'audiooutput'));
    } catch {
      // Ignore device enumeration errors if permissions are not granted yet
    }
  }, []);

  const refreshModels = useCallback(async (baseUrl: string, apiKey?: string) => {
    const normalized = normalizeBaseUrl(baseUrl);
    if (!normalized) {
      setAvailableModels([]);
      setModelsError(null);
      return;
    }
    setModelsLoading(true);
    setModelsError(null);
    try {
      const models = await fetchLlmModels(normalized, apiKey);
      setAvailableModels(models);
      if (models.length === 0) {
        setModelsError('No models returned by endpoint. Enter a model ID below.');
      }
    } catch (err) {
      setAvailableModels([]);
      setModelsError(extractErrorMessage(err, 'Could not fetch models from endpoint.'));
    } finally {
      setModelsLoading(false);
    }
  }, []);

  const updateLocalExperiments = useCallback(
    (patch: Partial<ExperimentsSettings>) => {
      experimentsMutationSeqRef.current += 1;
      setExperiments((prev) => ({ ...prev, ...patch }));
    },
    [],
  );

  const persistExperiments = useCallback(
    async (patch: Partial<ExperimentsSettings>, marksCallDirty = false) => {
      const changed = (
        Object.keys(patch) as (keyof ExperimentsSettings)[]
      ).some((key) => persistedExperimentsRef.current[key] !== patch[key]);
      if (!changed) {
        return;
      }

      const requestSeq = ++experimentsMutationSeqRef.current;
      setExperiments((prev) => ({ ...prev, ...patch }));
      setExperimentsError(null);
      if (marksCallDirty && inCallRef.current) {
        setCallSettingsDirty(true);
      }

      const run = persistQueueRef.current.then(async () => {
        try {
          const updated = await saveExperimentsSettings(patch);
          const merged = { ...DEFAULT_EXPERIMENTS, ...updated };
          if (sttSwitchingRef.current) {
            persistedExperimentsRef.current = {
              ...merged,
              stt_engine: persistedExperimentsRef.current.stt_engine,
            };
          } else {
            persistedExperimentsRef.current = merged;
          }
          if (experimentsMutationSeqRef.current === requestSeq) {
            if (sttSwitchingRef.current) {
              setExperiments((prev) => ({
                ...merged,
                stt_engine: prev.stt_engine,
              }));
            } else {
              setExperiments(merged);
            }
          }
        } catch (err) {
          setExperimentsError(
            extractErrorMessage(err, 'Failed to save Experiments settings.'),
          );
        }
      });
      persistQueueRef.current = run;
      await run;
    },
    [],
  );

  const handleSttEngineChange = useCallback(
    async (nextEngine: SttEngine) => {
      if (sttSwitching || nextEngine === experiments.stt_engine) {
        return;
      }
      const prevEngine = experiments.stt_engine;
      updateLocalExperiments({ stt_engine: nextEngine });
      sttSwitchingRef.current = true;
      setSttSwitching(true);
      setSttSwitchingTarget(nextEngine);
      setSttError(null);
      try {
        const res = await setSttEngine(nextEngine);
        persistedExperimentsRef.current = {
          ...persistedExperimentsRef.current,
          stt_engine: res.engine,
        };
        updateLocalExperiments({ stt_engine: res.engine });
      } catch (err) {
        updateLocalExperiments({ stt_engine: prevEngine });
        setSttError(
          extractErrorMessage(err, 'Failed to switch speech-to-text engine.'),
        );
      } finally {
        sttSwitchingRef.current = false;
        setSttSwitching(false);
        setSttSwitchingTarget(null);
      }
    },
    [experiments.stt_engine, sttSwitching, updateLocalExperiments],
  );

  const loadPrompts = useCallback(async (personaId: string) => {
    const requestId = ++promptRequestIdRef.current;
    setPromptLoading(true);
    setPromptStatus(null);
    try {
      const bundle = await getPersonaPrompts(personaId);
      if (promptRequestIdRef.current !== requestId) return;
      setPromptBundle(bundle);
      setPromptDraft(bundle.active_nsfw_prompt);
    } catch (err) {
      if (promptRequestIdRef.current !== requestId) return;
      setPromptStatus(extractErrorMessage(err, 'Failed to load prompt.'));
    } finally {
      if (promptRequestIdRef.current === requestId) {
        setPromptLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    setTestResult(null);
    setTestError(null);
  }, [experiments.base_url, experiments.model, experiments.api_key]);

  useEffect(() => {
    if (!settingsOpen) return;
    void loadAudioDevices();
    let cancelled = false;
    void (async () => {
      try {
        const data = await getExperimentsSettings();
        if (cancelled) return;
        const merged = { ...DEFAULT_EXPERIMENTS, ...data };
        persistedExperimentsRef.current = merged;
        experimentsMutationSeqRef.current += 1;
        setExperiments(merged);
        setExperimentsError(null);
        setSttError(null);
        if (merged.base_url) {
          void refreshModels(merged.base_url, merged.api_key);
        }
      } catch {
        // Keep safe defaults if backend is unreachable
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [settingsOpen, loadAudioDevices, refreshModels]);

  useEffect(() => {
    if (!settingsOpen || !experimentsOpen || !promptEditorOpen) return;
    void loadPrompts(promptPersonaId);
  }, [settingsOpen, experimentsOpen, promptEditorOpen, promptPersonaId, loadPrompts]);

  // Auto-dim for bedside after 15s of inactivity
  useEffect(() => {
    if (!inCall || !autoDimBedside || isDimmed || settingsOpen || transcriptOpen) {
      return;
    }
    const t = window.setTimeout(() => setIsDimmed(true), 15000);
    return () => window.clearTimeout(t);
  }, [
    inCall,
    autoDimBedside,
    isDimmed,
    settingsOpen,
    transcriptOpen,
    voiceState,
    transcript.length,
    streamingReply,
  ]);

  useEffect(() => {
    if (transcriptOpen && transcriptEndRef.current) {
      transcriptEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [transcript, streamingReply, transcriptOpen]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (stopPreviewRef.current) stopPreviewRef.current();
      if (refreshTimerRef.current !== null) {
        window.clearTimeout(refreshTimerRef.current);
      }
      if (restartTimerRef.current !== null) {
        window.clearTimeout(restartTimerRef.current);
        restartTimerRef.current = null;
      }
      voiceSessionRef.current?.disconnect();
    };
  }, []);

  const handlePreview = (persona: Persona) => {
    if (stopPreviewRef.current) {
      stopPreviewRef.current();
      stopPreviewRef.current = null;
    }
    if (previewingId === persona.id) {
      setPreviewingId(null);
      return;
    }
    setPreviewingId(persona.id);
    stopPreviewRef.current = playVoicePreview(persona.voiceFreqs, () => {
      setPreviewingId((curr) => (curr === persona.id ? null : curr));
      stopPreviewRef.current = null;
    });
  };

  const mapAgentStateToVisual = useCallback((state: AgentState): VoiceVisualState => {
    if (state === 'THINKING') return 'thinking';
    if (state === 'SPEAKING') return 'speaking';
    return isMutedRef.current ? 'muted' : 'listening';
  }, []);

  const startCall = useCallback(
    async (
      persona: Persona,
      options: { starterId?: StarterId; resumeCall?: PastCallView } = {},
    ) => {
      if (stopPreviewRef.current) {
        stopPreviewRef.current();
        stopPreviewRef.current = null;
        setPreviewingId(null);
      }
      if (refreshTimerRef.current !== null) {
        window.clearTimeout(refreshTimerRef.current);
        refreshTimerRef.current = null;
      }

      sessionIdRef.current = null;
      streamingReplyRef.current = '';
      isMutedRef.current = false;
      activePersonaRef.current = persona;
      inCallRef.current = true;

      setActivePersona(persona);
      setIsMuted(false);
      setIsDimmed(false);
      setTranscriptOpen(false);
      setCallError(null);
      setStreamingReply('');
      setVoiceState('connecting');

      let openingText = persona.defaultGreeting;
      if (options.resumeCall) {
        setTranscript([...options.resumeCall.transcript]);
        openingText = "Picking back up—how's that going now?";
      } else if (options.starterId && persona.starterOpenings[options.starterId]) {
        setTranscript([]);
        openingText = persona.starterOpenings[options.starterId];
      } else {
        setTranscript([]);
      }

      setInCall(true);

      const ttsSpeed =
        voicePace === 'unhurried' ? 0.9 : voicePace === 'brisk' ? 1.12 : 1.0;
      const vadMinSilenceMs =
        silencePatience === 'short' ? 450 : silencePatience === 'patient' ? 1100 : 700;

      const session = voiceSessionRef.current!;
      try {
        await session.connect({
          userId: DEFAULT_USER_ID,
          personaId: persona.id,
          personaName: persona.name,
          voice: persona.kokoroVoice,
          ttsSpeed,
          vadMinSilenceMs,
          allowBargeIn,
          rememberDetails,
          incognito: incognitoDefault,
          openingText,
          resumeFromSessionId: options.resumeCall?.sessionId,
          selectedMicId,
          selectedSpeakerId,
          muted: false,
          onSession: (info) => {
            sessionIdRef.current = info.session_id;
            setCallError(null);
            setVoiceState((curr) =>
              curr === 'connecting' ? (isMutedRef.current ? 'muted' : 'listening') : curr,
            );
            void loadAudioDevices();
          },
          onAgentState: (state) => {
            setVoiceState(mapAgentStateToVisual(state));
          },
          onTranscript: (text) => {
            const trimmed = text.trim();
            if (!trimmed) return;
            setTranscript((prev) => [
              ...prev,
              { id: `you-${Date.now()}-${prev.length}`, speaker: 'You', text: trimmed },
            ]);
          },
          onLlmChunk: (token) => {
            streamingReplyRef.current += token;
            setStreamingReply(streamingReplyRef.current);
          },
          onTurnEnd: () => {
            const completed = streamingReplyRef.current.trim();
            streamingReplyRef.current = '';
            setStreamingReply('');
            if (completed) {
              const speakerName = activePersonaRef.current.name;
              setTranscript((prev) => [
                ...prev,
                {
                  id: `ai-${Date.now()}-${prev.length}`,
                  speaker: speakerName,
                  text: completed,
                },
              ]);
            }
          },
          onInterrupted: () => {
            streamingReplyRef.current = '';
            setStreamingReply('');
          },
          onError: (err) => {
            const message =
              err instanceof Error
                ? err.message
                : err.message || 'Voice connection failed';
            setCallError(message);
            setVoiceState('disconnected');
          },
          onClose: (event) => {
            if (!inCallRef.current) return;
            if (!event.wasClean && event.code !== 1000) {
              setCallError(
                'Voice connection closed — verify the FastAPI backend is running on port 8000.',
              );
            }
            setVoiceState('disconnected');
          },
        });
      } catch (err) {
        setCallError(extractErrorMessage(err, 'Unable to start voice session.'));
        setVoiceState('disconnected');
      }
    },
    [
      allowBargeIn,
      incognitoDefault,
      loadAudioDevices,
      mapAgentStateToVisual,
      rememberDetails,
      selectedMicId,
      selectedSpeakerId,
      silencePatience,
      voicePace,
    ],
  );

  const endCall = useCallback(() => {
    if (restartTimerRef.current !== null) {
      window.clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
    inCallRef.current = false;
    voiceSessionRef.current?.disconnect();
    sessionIdRef.current = null;
    streamingReplyRef.current = '';

    setStreamingReply('');
    setIsDimmed(false);
    setTranscriptOpen(false);
    setCallError(null);
    setIsMuted(false);
    setVoiceState('idle');
    setInCall(false);
    setCallSettingsDirty(false);

    if (!incognitoDefault) {
      void loadPastCalls();
      void loadFacts();
      refreshTimerRef.current = window.setTimeout(() => {
        void loadPastCalls();
        void loadFacts();
      }, 900);
    }
  }, [incognitoDefault, loadFacts, loadPastCalls]);

  const handleRestartCall = useCallback(() => {
    const persona = activePersonaRef.current;
    endCall();
    setCallSettingsDirty(false);
    restartTimerRef.current = window.setTimeout(() => {
      restartTimerRef.current = null;
      void startCall(persona);
    }, 150);
  }, [endCall, startCall]);

  const handleTestConnection = useCallback(async () => {
    const normalized = normalizeBaseUrl(experiments.base_url);
    if (!normalized) {
      setTestResult(null);
      setTestError('Enter a base URL first.');
      return;
    }
    setTestLoading(true);
    setTestResult(null);
    setTestError(null);
    try {
      const res = await testLlmConnection(
        normalized,
        experiments.api_key || undefined,
        experiments.model || undefined,
      );
      setTestResult(res);
      if (!res.ok) {
        setTestError(res.error || 'Connection test failed.');
      }
    } catch (err) {
      setTestError(extractErrorMessage(err, 'Connection test failed.'));
    } finally {
      setTestLoading(false);
    }
  }, [experiments.api_key, experiments.base_url, experiments.model]);

  const handleSavePrompt = useCallback(async () => {
    setPromptSaving(true);
    setPromptStatus(null);
    try {
      const bundle = await saveNsfwPromptOverride(promptPersonaId, promptDraft);
      setPromptBundle(bundle);
      setPromptDraft(bundle.active_nsfw_prompt);
      setPromptStatus('Saved.');
      if (inCallRef.current) {
        setCallSettingsDirty(true);
      }
    } catch (err) {
      setPromptStatus(extractErrorMessage(err, 'Failed to save prompt.'));
    } finally {
      setPromptSaving(false);
    }
  }, [promptDraft, promptPersonaId]);

  const handleResetPrompt = useCallback(async () => {
    setPromptSaving(true);
    setPromptStatus(null);
    try {
      const bundle = await resetNsfwPromptOverride(promptPersonaId);
      setPromptBundle(bundle);
      setPromptDraft(bundle.active_nsfw_prompt);
      setPromptStatus('Reset to default.');
      if (inCallRef.current) {
        setCallSettingsDirty(true);
      }
    } catch (err) {
      setPromptStatus(extractErrorMessage(err, 'Failed to reset prompt.'));
    } finally {
      setPromptSaving(false);
    }
  }, [promptPersonaId]);

  const toggleMute = () => {
    const nextMuted = !isMuted;
    isMutedRef.current = nextMuted;
    setIsMuted(nextMuted);
    voiceSessionRef.current?.setMuted(nextMuted);

    if (nextMuted) {
      setVoiceState('muted');
    } else {
      setVoiceState((curr) => (curr === 'muted' || curr === 'idle' ? 'listening' : curr));
    }
  };

  const handleSendNote = async (e: React.FormEvent) => {
    e.preventDefault();
    const text = noteInput.trim();
    if (!text || sendingNote) return;

    setNoteInput('');
    setSendingNote(true);
    setCallError(null);
    setTranscript((prev) => [
      ...prev,
      { id: `you-${Date.now()}-${prev.length}`, speaker: 'You', text },
    ]);

    const prevState = voiceState;
    if (
      prevState === 'listening' ||
      prevState === 'idle' ||
      prevState === 'muted' ||
      prevState === 'disconnected'
    ) {
      setVoiceState('thinking');
    }

    try {
      const res = await apiClient.sendTextChat(
        sessionIdRef.current,
        text,
        activePersona.kokoroVoice,
      );
      sessionIdRef.current = res.session_id;
      setTranscript((prev) => [
        ...prev,
        {
          id: `ai-${Date.now()}-${prev.length}`,
          speaker: activePersona.name,
          text: res.assistant_message,
        },
      ]);
      setVoiceState((curr) => {
        if (curr !== 'thinking') return curr;
        if (prevState === 'disconnected') return 'disconnected';
        return isMutedRef.current ? 'muted' : 'listening';
      });
    } catch (err) {
      setCallError(
        extractErrorMessage(err, 'Backend offline — unable to send text note.'),
      );
      setVoiceState((curr) =>
        curr === 'thinking'
          ? isMutedRef.current
            ? 'muted'
            : 'disconnected'
          : curr,
      );
    } finally {
      setSendingNote(false);
    }
  };

  const handleAddMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newMemoryText.trim();
    if (!trimmed || memorySubmitting) return;

    setMemorySubmitting(true);
    setDataError(null);
    try {
      const created = await apiClient.createFact(trimmed, 'personal', DEFAULT_USER_ID);
      setMemories((prev) => [created, ...prev]);
      setNewMemoryText('');
      setHealthError((prev) => (isConnectionErrorMessage(prev) ? null : prev));
    } catch (err) {
      setDataError(extractErrorMessage(err, 'Unable to save memory detail.'));
    } finally {
      setMemorySubmitting(false);
    }
  };

  const handleDeleteMemory = async (factId: number) => {
    setDataError(null);
    try {
      await apiClient.deleteFact(factId);
      setMemories((prev) => prev.filter((m) => m.id !== factId));
      setHealthError((prev) => (isConnectionErrorMessage(prev) ? null : prev));
    } catch (err) {
      setDataError(extractErrorMessage(err, 'Unable to remove memory detail.'));
    }
  };

  const handleClearHistory = async () => {
    if (!confirmClearHistory) {
      setConfirmClearHistory(true);
      setSettingsError(null);
      return;
    }
    try {
      await apiClient.clearPastCalls(DEFAULT_USER_ID);
      setPastCalls([]);
      setConfirmClearHistory(false);
      setSettingsError(null);
      setDataError(null);
      setHealthError((prev) => (isConnectionErrorMessage(prev) ? null : prev));
    } catch (err) {
      const msg = extractErrorMessage(err, 'Unable to clear call history.');
      setSettingsError(msg);
      setDataError(msg);
      setConfirmClearHistory(false);
    }
  };

  const handleWipeMemory = async () => {
    if (!confirmWipeMemory) {
      setConfirmWipeMemory(true);
      setSettingsError(null);
      return;
    }
    try {
      await apiClient.wipeFacts(DEFAULT_USER_ID);
      setMemories([]);
      setConfirmWipeMemory(false);
      setSettingsError(null);
      setDataError(null);
      setHealthError((prev) => (isConnectionErrorMessage(prev) ? null : prev));
    } catch (err) {
      const msg = extractErrorMessage(err, 'Unable to wipe memory.');
      setSettingsError(msg);
      setDataError(msg);
      setConfirmWipeMemory(false);
    }
  };

  const filteredCalls = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return pastCalls;
    return pastCalls.filter(
      (c) =>
        c.personaName.toLowerCase().includes(q) ||
        c.summary.toLowerCase().includes(q) ||
        c.transcript.some((line) => line.text.toLowerCase().includes(q)),
    );
  }, [pastCalls, searchQuery]);

  const latestCall = pastCalls[0] || null;

  const statusCue =
    voiceState === 'connecting'
      ? 'Connecting...'
      : voiceState === 'listening'
        ? 'Listening'
        : voiceState === 'thinking'
          ? 'Thinking...'
          : voiceState === 'speaking'
            ? 'Speaking'
            : voiceState === 'muted'
              ? 'Muted'
              : voiceState === 'disconnected'
                ? 'Disconnected'
                : 'Ready';

  const micAnalyserRef = voiceSessionRef.current.micAnalyserRef;
  const playbackAnalyserRef = voiceSessionRef.current.playbackAnalyserRef;

  return (
    <div
      className={`${theme === 'dark' ? 'dark' : ''} min-h-screen w-full transition-colors duration-200`}
      style={{
        backgroundColor: isDimmed ? '#0B0A09' : 'var(--bg-canvas)',
        color: 'var(--text-primary)',
        fontFamily: 'var(--font-sans)',
      }}
    >
      {/* ================================================================== */}
      {/* 1. PERSISTENT SHELL (DASHBOARD VIEWS)                              */}
      {/* ================================================================== */}
      {!inCall && (
        <div className="min-h-screen flex flex-col md:flex-row">
          {/* Desktop Left Rail (224px) */}
          <aside
            className="hidden md:flex md:w-[224px] md:shrink-0 md:flex-col md:justify-between border-r"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
          >
            <div>
              {/* Wordmark */}
              <div className="px-5 pt-7 pb-6">
                <span className="text-[16px] font-medium tracking-tight">
                  TalkBuddy
                </span>
              </div>

              {/* Navigation */}
              <nav className="px-3 space-y-1" aria-label="Primary navigation">
                {(
                  [
                    { id: 'talk', label: 'Talk' },
                    { id: 'past', label: 'Past calls' },
                    { id: 'memory', label: 'Memory' },
                  ] as const
                ).map((item) => {
                  const active = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveTab(item.id)}
                      className="w-full text-left px-3 py-2 rounded-[6px] text-[14px] font-normal transition-colors cursor-pointer"
                      style={{
                        backgroundColor: active ? 'var(--bg-hover)' : 'transparent',
                        color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                      }}
                    >
                      <span className={active ? 'font-medium' : 'font-normal'}>
                        {item.label}
                      </span>
                    </button>
                  );
                })}
              </nav>
            </div>

            {/* Bottom Rail: Room sound + Settings */}
            <div className="px-4 pb-5 space-y-5">
              <div>
                <div
                  className="text-[12px] font-medium mb-2 px-1"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Room sound
                </div>
                <div className="grid grid-cols-2 gap-1">
                  {ROOM_SOUNDS.map((sound) => {
                    const selected = roomSound === sound.id;
                    return (
                      <button
                        key={sound.id}
                        onClick={() => setRoomSound(sound.id)}
                        className="px-2.5 py-1.5 rounded-[6px] text-[12px] text-left transition-colors cursor-pointer"
                        style={{
                          backgroundColor: selected ? 'var(--bg-hover)' : 'transparent',
                          color: selected ? 'var(--text-primary)' : 'var(--text-muted)',
                        }}
                      >
                        <span className={selected ? 'font-medium' : 'font-normal'}>
                          {sound.label}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div
                className="pt-3 border-t"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <button
                  onClick={() => setSettingsOpen(true)}
                  className="w-full flex items-center gap-2 px-2.5 py-2 rounded-[6px] text-[14px] font-normal transition-colors cursor-pointer hover:opacity-85"
                  style={{ color: 'var(--text-muted)' }}
                >
                  <Settings className="w-4 h-4" strokeWidth={1.5} />
                  <span>Settings</span>
                </button>
              </div>
            </div>
          </aside>

          {/* Mobile Top Bar */}
          <header
            className="md:hidden sticky top-0 z-20 px-5 py-4 border-b flex items-center justify-between"
            style={{
              backgroundColor: 'var(--bg-canvas)',
              borderColor: 'var(--border-hairline)',
            }}
          >
            <span className="text-[16px] font-medium">TalkBuddy</span>
            <button
              onClick={() => setSettingsOpen(true)}
              className="p-2 rounded-[6px] cursor-pointer"
              style={{ color: 'var(--text-muted)' }}
              aria-label="Settings"
            >
              <Settings className="w-4 h-4" strokeWidth={1.5} />
            </button>
          </header>

          {/* Main Content Area */}
          <main className="flex-1 pb-24 md:pb-16">
            <div className="w-full max-w-2xl mx-auto px-5 sm:px-8 pt-10 sm:pt-14">
              {backendError && (
                <div
                  role="status"
                  className="mb-7 px-3.5 py-2.5 rounded-[6px] border flex items-center justify-between gap-3 text-[13px]"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-muted)',
                  }}
                >
                  <span style={{ color: 'var(--accent)' }}>{backendError}</span>
                  <button
                    onClick={() => void refreshDashboardData()}
                    className="px-2.5 py-1 rounded-[6px] border text-[12px] shrink-0 cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    Retry
                  </button>
                </div>
              )}

              {/* ============================================================ */}
              {/* 2. TALK VIEW                                                 */}
              {/* ============================================================ */}
              {activeTab === 'talk' && (
                <div className="space-y-9">
                  {/* Single Instrument Serif Greeting */}
                  <h1 className="font-serif-display text-[28px] font-normal leading-tight">
                    {greeting}
                  </h1>

                  {/* Resume Last Call Row (flat, bottom hairline only) */}
                  {latestCall && (
                    <div
                      className="pb-5 border-b flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                      style={{ borderColor: 'var(--border-hairline)' }}
                    >
                      <div className="space-y-0.5">
                        <div className="text-[14px] font-medium">
                          Last call · {latestCall.durationLabel} · {latestCall.shortTopic}
                        </div>
                        <div
                          className="text-[12px] font-normal"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          {latestCall.personaName} · {latestCall.dateLabel}
                        </div>
                      </div>

                      <button
                        onClick={() => {
                          const target =
                            PERSONAS.find((p) => p.id === latestCall.personaId) ||
                            PERSONAS[0];
                          void startCall(target, { resumeCall: latestCall });
                        }}
                        className="px-3.5 py-2 rounded-[6px] border text-[14px] font-normal self-start sm:self-auto transition-colors cursor-pointer"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--text-primary)',
                        }}
                      >
                        Continue
                      </button>
                    </div>
                  )}

                  {/* Quick Starters */}
                  <div className="flex flex-wrap gap-2">
                    {STARTERS.map((starter) => (
                      <button
                        key={starter.id}
                        onClick={() =>
                          void startCall(PERSONAS[0], { starterId: starter.id })
                        }
                        className="px-3.5 py-2 rounded-[6px] border text-[14px] font-normal transition-colors cursor-pointer"
                        style={{
                          backgroundColor: 'var(--bg-surface)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--text-primary)',
                        }}
                      >
                        {starter.label}
                      </button>
                    ))}
                  </div>

                  {/* Your people */}
                  <section className="pt-1">
                    <h2
                      className="text-[12px] font-medium mb-3"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Your people
                    </h2>

                    <div>
                      {PERSONAS.map((persona) => {
                        const isPreviewing = previewingId === persona.id;
                        const matchingCall = pastCalls.find(
                          (c) => c.personaId === persona.id,
                        );
                        const lastSpokenLabel = matchingCall
                          ? matchingCall.dateLabel
                          : callsLoaded
                            ? 'New'
                            : persona.lastSpoken;

                        return (
                          <div
                            key={persona.id}
                            className="py-4 border-b flex flex-col sm:flex-row sm:items-center justify-between gap-4"
                            style={{ borderColor: 'var(--border-hairline)' }}
                          >
                            <div className="flex items-center gap-3.5 min-w-0">
                              <div
                                className="w-10 h-10 rounded-[6px] shrink-0 flex items-center justify-center text-[14px] font-medium"
                                style={{
                                  backgroundColor: 'var(--bg-surface)',
                                  color: 'var(--text-muted)',
                                }}
                              >
                                {persona.initial}
                              </div>

                              <div className="min-w-0">
                                <div className="flex items-baseline gap-2.5">
                                  <span className="text-[16px] font-medium">
                                    {persona.name}
                                  </span>
                                  <span
                                    className="text-[12px] font-normal"
                                    style={{ color: 'var(--text-muted)' }}
                                  >
                                    {lastSpokenLabel}
                                  </span>
                                </div>
                                <div
                                  className="text-[14px] font-normal mt-0.5"
                                  style={{ color: 'var(--text-muted)' }}
                                >
                                  {persona.line}
                                </div>
                              </div>
                            </div>

                            <div className="flex items-center gap-2 shrink-0">
                              <button
                                onClick={() => handlePreview(persona)}
                                className="px-3 py-1.5 rounded-[6px] border text-[14px] font-normal inline-flex items-center cursor-pointer transition-colors"
                                style={{
                                  backgroundColor: isPreviewing
                                    ? 'var(--bg-hover)'
                                    : 'transparent',
                                  borderColor: 'var(--border-hairline)',
                                  color: isPreviewing
                                    ? 'var(--text-primary)'
                                    : 'var(--text-muted)',
                                }}
                              >
                                {isPreviewing && <PreviewLine />}
                                <span>Listen</span>
                              </button>

                              <button
                                onClick={() => void startCall(persona)}
                                className="px-3.5 py-1.5 rounded-[6px] text-[14px] font-medium inline-flex items-center gap-1.5 cursor-pointer transition-opacity hover:opacity-90"
                                style={{
                                  backgroundColor: 'var(--accent)',
                                  color: '#EDEAE4',
                                }}
                              >
                                <Phone className="w-3.5 h-3.5" strokeWidth={1.5} />
                                <span>Call</span>
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </section>
                </div>
              )}

              {/* ============================================================ */}
              {/* 3. PAST CALLS VIEW                                           */}
              {/* ============================================================ */}
              {activeTab === 'past' && (
                <div className="space-y-8">
                  <h1 className="text-[16px] font-medium">Past calls</h1>

                  <div
                    className="flex items-center gap-2.5 px-3 py-2 rounded-[6px] border"
                    style={{
                      backgroundColor: 'var(--bg-surface)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <Search
                      className="w-4 h-4 shrink-0"
                      strokeWidth={1.5}
                      style={{ color: 'var(--text-muted)' }}
                    />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Search calls"
                      className="w-full bg-transparent text-[14px] font-normal outline-none"
                      style={{ color: 'var(--text-primary)' }}
                    />
                    {searchQuery && (
                      <button
                        onClick={() => setSearchQuery('')}
                        className="text-[12px] cursor-pointer"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        Clear
                      </button>
                    )}
                  </div>

                  {callsLoading && pastCalls.length === 0 ? (
                    <p
                      className="text-[14px] font-normal py-6"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Loading past calls...
                    </p>
                  ) : filteredCalls.length === 0 ? (
                    <p
                      className="text-[14px] font-normal py-6"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      No past calls found.
                    </p>
                  ) : (
                    <div>
                      {filteredCalls.map((call) => {
                        const isExpanded = !!expandedCallIds[call.sessionId];
                        return (
                          <div
                            key={call.sessionId}
                            className="py-4 border-b"
                            style={{ borderColor: 'var(--border-hairline)' }}
                          >
                            <button
                              onClick={() =>
                                setExpandedCallIds((prev) => ({
                                  ...prev,
                                  [call.sessionId]: !prev[call.sessionId],
                                }))
                              }
                              className="w-full text-left flex items-start justify-between gap-4 cursor-pointer"
                            >
                              <div className="space-y-1">
                                <div
                                  className="text-[12px] font-normal"
                                  style={{ color: 'var(--text-muted)' }}
                                >
                                  {call.personaName} · {call.dateLabel} ·{' '}
                                  {call.durationLabel}
                                </div>
                                <div className="text-[14px] font-normal">
                                  {call.summary}
                                </div>
                              </div>

                              <span
                                className="mt-1 shrink-0"
                                style={{ color: 'var(--text-muted)' }}
                              >
                                {isExpanded ? (
                                  <ChevronUp className="w-4 h-4" strokeWidth={1.5} />
                                ) : (
                                  <ChevronDown className="w-4 h-4" strokeWidth={1.5} />
                                )}
                              </span>
                            </button>

                            {isExpanded && (
                              <div
                                className="mt-4 pt-3 space-y-3 pl-3 border-l"
                                style={{ borderColor: 'var(--border-hairline)' }}
                              >
                                {call.transcript.length === 0 ? (
                                  <p
                                    className="text-[13px] font-normal"
                                    style={{ color: 'var(--text-muted)' }}
                                  >
                                    No transcript recorded for this call.
                                  </p>
                                ) : (
                                  call.transcript.map((line) => (
                                    <div key={line.id} className="space-y-0.5">
                                      <div
                                        className="text-[12px] font-medium"
                                        style={{
                                          color:
                                            line.speaker === 'You'
                                              ? 'var(--text-muted)'
                                              : 'var(--accent)',
                                        }}
                                      >
                                        {line.speaker}
                                      </div>
                                      <p className="text-[14px] font-normal leading-relaxed">
                                        {line.text}
                                      </p>
                                    </div>
                                  ))
                                )}

                                <div className="pt-2">
                                  <button
                                    onClick={() => {
                                      const target =
                                        PERSONAS.find((p) => p.id === call.personaId) ||
                                        PERSONAS[0];
                                      void startCall(target, { resumeCall: call });
                                    }}
                                    className="px-3 py-1.5 rounded-[6px] border text-[14px] font-normal cursor-pointer"
                                    style={{
                                      backgroundColor: 'var(--bg-surface)',
                                      borderColor: 'var(--border-hairline)',
                                      color: 'var(--text-primary)',
                                    }}
                                  >
                                    Continue call
                                  </button>
                                </div>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {/* ============================================================ */}
              {/* 4. MEMORY VIEW                                               */}
              {/* ============================================================ */}
              {activeTab === 'memory' && (
                <div className="space-y-8">
                  <div className="space-y-1.5">
                    <h1 className="text-[16px] font-medium">Memory</h1>
                    <p
                      className="text-[14px] font-normal"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Details kept in mind across calls. Remove anything anytime.
                    </p>
                  </div>

                  <form
                    onSubmit={(e) => void handleAddMemory(e)}
                    className="flex items-center gap-2"
                  >
                    <input
                      type="text"
                      value={newMemoryText}
                      onChange={(e) => setNewMemoryText(e.target.value)}
                      placeholder="Add a note..."
                      className="flex-1 px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none"
                      style={{
                        backgroundColor: 'var(--bg-surface)',
                        borderColor: 'var(--border-hairline)',
                        color: 'var(--text-primary)',
                      }}
                    />
                    <button
                      type="submit"
                      disabled={!newMemoryText.trim() || memorySubmitting}
                      className="px-3.5 py-2 rounded-[6px] text-[14px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
                      style={{
                        backgroundColor: 'var(--accent)',
                        color: '#EDEAE4',
                      }}
                    >
                      <Plus className="w-4 h-4" strokeWidth={1.5} />
                      <span>Add</span>
                    </button>
                  </form>

                  {memoriesLoading && memories.length === 0 ? (
                    <p
                      className="text-[14px] font-normal py-6"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Loading saved details...
                    </p>
                  ) : memories.length === 0 ? (
                    <p
                      className="text-[14px] font-normal py-6"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      No saved details.
                    </p>
                  ) : (
                    <div>
                      {memories.map((item) => (
                        <div
                          key={item.id}
                          className="py-3.5 border-b flex items-center justify-between gap-4"
                          style={{ borderColor: 'var(--border-hairline)' }}
                        >
                          <span className="text-[14px] font-normal">
                            {item.fact_text}
                          </span>
                          <button
                            onClick={() => void handleDeleteMemory(item.id)}
                            className="p-1.5 rounded-[6px] cursor-pointer transition-opacity hover:opacity-75"
                            style={{ color: 'var(--text-muted)' }}
                            aria-label="Remove detail"
                          >
                            <X className="w-4 h-4" strokeWidth={1.5} />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </main>

          {/* Mobile Bottom Tab Bar */}
          <nav
            className="md:hidden fixed bottom-0 inset-x-0 z-20 border-t px-3 py-2 grid grid-cols-3 gap-1"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
            aria-label="Mobile navigation"
          >
            {(
              [
                { id: 'talk', label: 'Talk' },
                { id: 'past', label: 'Past calls' },
                { id: 'memory', label: 'Memory' },
              ] as const
            ).map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className="py-2 rounded-[6px] text-[12px] text-center cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-hover)' : 'transparent',
                    color: active ? 'var(--text-primary)' : 'var(--text-muted)',
                  }}
                >
                  <span className={active ? 'font-medium' : 'font-normal'}>
                    {tab.label}
                  </span>
                </button>
              );
            })}
          </nav>
        </div>
      )}

      {/* ================================================================== */}
      {/* 5. ACTIVE CALL STAGE                                               */}
      {/* ================================================================== */}
      {inCall && (
        <div
          className="h-screen w-full flex overflow-hidden"
          onClick={() => {
            if (isDimmed) setIsDimmed(false);
          }}
        >
          <div className="flex-1 flex flex-col justify-between min-w-0 relative">
            {/* Top Bar */}
            <header
              className={`w-full px-5 sm:px-8 py-5 flex items-center justify-between transition-opacity duration-300 ${
                isDimmed ? 'opacity-0 pointer-events-none' : 'opacity-100'
              }`}
              onClick={(e) => e.stopPropagation()}
            >
              <button
                onClick={endCall}
                className="p-2 rounded-[6px] cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
                aria-label="Back to dashboard"
              >
                <ArrowLeft className="w-4 h-4" strokeWidth={1.5} />
              </button>

              <div className="flex items-center gap-2 relative">
                <button
                  onClick={() => {
                    setTranscriptOpen(false);
                    setIsDimmed(true);
                  }}
                  className="px-3 py-1.5 rounded-[6px] border text-[12px] font-normal cursor-pointer"
                  style={{
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-muted)',
                  }}
                >
                  Dim
                </button>

                <button
                  onClick={() => setSettingsOpen(true)}
                  className="p-2 rounded-[6px] border cursor-pointer"
                  style={{
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-muted)',
                  }}
                  aria-label="Settings"
                >
                  <Settings className="w-4 h-4" strokeWidth={1.5} />
                </button>
              </div>
            </header>

            {/* Center Stage */}
            <main className="flex-1 flex flex-col items-center justify-center px-6 text-center">
              <h1
                className="font-serif-display text-[28px] font-normal mb-5 transition-opacity duration-300"
                style={{ opacity: isDimmed ? 0.5 : 1 }}
              >
                {activePersona.name}
              </h1>

              <AcousticThread
                voiceState={voiceState}
                micAnalyserRef={micAnalyserRef}
                playbackAnalyserRef={playbackAnalyserRef}
                theme={theme}
                isDimmed={isDimmed}
              />

              <p
                className={`mt-4 text-[14px] font-normal transition-opacity duration-300 ${
                  isDimmed ? 'opacity-0 pointer-events-none' : 'opacity-100'
                }`}
                style={{
                  color:
                    voiceState === 'thinking' || voiceState === 'connecting'
                      ? 'var(--accent-think)'
                      : 'var(--text-muted)',
                }}
              >
                {statusCue}
              </p>

              {callError && !isDimmed && (
                <div
                  role="alert"
                  className="mt-5 max-w-sm px-3.5 py-2.5 rounded-[6px] border text-[13px] flex items-center justify-between gap-3 text-left"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--accent)',
                  }}
                  onClick={(e) => e.stopPropagation()}
                >
                  <span>{callError}</span>
                  <button
                    onClick={() => setCallError(null)}
                    className="p-1 rounded-[6px] cursor-pointer shrink-0"
                    style={{ color: 'var(--text-muted)' }}
                    aria-label="Dismiss error"
                  >
                    <X className="w-3.5 h-3.5" strokeWidth={1.5} />
                  </button>
                </div>
              )}
            </main>

            {/* Bottom Control Bar */}
            <footer
              className={`w-full px-5 py-6 transition-opacity duration-300 ${
                isDimmed ? 'opacity-0 pointer-events-none' : 'opacity-100'
              }`}
              onClick={(e) => e.stopPropagation()}
            >
              <div className="max-w-sm mx-auto flex items-center justify-center gap-2.5">
                <button
                  onClick={toggleMute}
                  className="flex-1 py-2.5 px-3 rounded-[6px] border text-[14px] font-normal inline-flex items-center justify-center gap-2 cursor-pointer"
                  style={{
                    backgroundColor: isMuted
                      ? 'var(--bg-hover)'
                      : 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: isMuted ? 'var(--accent)' : 'var(--text-primary)',
                  }}
                >
                  {isMuted ? (
                    <MicOff className="w-4 h-4" strokeWidth={1.5} />
                  ) : (
                    <Mic className="w-4 h-4" strokeWidth={1.5} />
                  )}
                  <span>{isMuted ? 'Unmute' : 'Mute'}</span>
                </button>

                <button
                  onClick={() => setTranscriptOpen((o) => !o)}
                  className="flex-1 py-2.5 px-3 rounded-[6px] border text-[14px] font-normal inline-flex items-center justify-center gap-2 cursor-pointer"
                  style={{
                    backgroundColor: transcriptOpen
                      ? 'var(--bg-hover)'
                      : 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    color: 'var(--text-primary)',
                  }}
                >
                  <MessageSquareText className="w-4 h-4" strokeWidth={1.5} />
                  <span>Transcript</span>
                </button>

                <button
                  onClick={endCall}
                  className="flex-1 py-2.5 px-3 rounded-[6px] text-[14px] font-medium inline-flex items-center justify-center gap-2 cursor-pointer transition-opacity hover:opacity-90"
                  style={{
                    backgroundColor: 'var(--accent)',
                    color: '#EDEAE4',
                  }}
                >
                  <PhoneOff className="w-4 h-4" strokeWidth={1.5} />
                  <span>End call</span>
                </button>
              </div>
            </footer>
          </div>

          {/* Collapsible Transcript Side Drawer / Mobile Bottom Sheet */}
          {transcriptOpen && !isDimmed && (
            <div
              className="fixed inset-0 bg-black/45 z-30 lg:hidden"
              onClick={() => setTranscriptOpen(false)}
              aria-hidden="true"
            />
          )}

          <aside
            className={`fixed lg:static inset-x-0 bottom-0 lg:inset-auto z-40 lg:z-20 flex flex-col border-t lg:border-t-0 lg:border-l transition-all duration-200 ${
              transcriptOpen && !isDimmed
                ? 'h-[70vh] lg:h-full lg:w-[360px] translate-y-0'
                : 'h-0 lg:h-full lg:w-0 translate-y-full lg:translate-y-0 overflow-hidden border-none pointer-events-none'
            }`}
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
            onClick={(e) => e.stopPropagation()}
            aria-label="Transcript"
          >
            <div
              className="px-5 py-4 border-b flex items-center justify-between shrink-0"
              style={{ borderColor: 'var(--border-hairline)' }}
            >
              <span className="text-[14px] font-medium">Transcript</span>
              <button
                onClick={() => setTranscriptOpen(false)}
                className="p-1 rounded-[6px] cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
                aria-label="Close transcript"
              >
                <X className="w-4 h-4" strokeWidth={1.5} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto px-5 py-5 space-y-5 flat-scroll">
              {transcript.length === 0 && !streamingReply && (
                <p
                  className="text-[13px] font-normal"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Conversation transcript will appear here.
                </p>
              )}

              {transcript.map((item) => (
                <div key={item.id} className="space-y-1">
                  <div
                    className="text-[12px] font-medium"
                    style={{
                      color:
                        item.speaker === 'You'
                          ? 'var(--text-muted)'
                          : 'var(--accent)',
                    }}
                  >
                    {item.speaker}
                  </div>
                  <p className="text-[14px] font-normal leading-relaxed">
                    {item.text}
                  </p>
                </div>
              ))}

              {streamingReply && (
                <div className="space-y-1">
                  <div
                    className="text-[12px] font-medium"
                    style={{ color: 'var(--accent)' }}
                  >
                    {activePersona.name}
                  </div>
                  <p className="text-[14px] font-normal leading-relaxed">
                    {streamingReply}
                  </p>
                </div>
              )}

              <div ref={transcriptEndRef} />
            </div>

            <form
              onSubmit={(e) => void handleSendNote(e)}
              className="p-4 border-t shrink-0"
              style={{ borderColor: 'var(--border-hairline)' }}
            >
              <div
                className="flex items-center gap-2 px-3 py-2 rounded-[6px] border"
                style={{
                  backgroundColor: 'var(--bg-canvas)',
                  borderColor: 'var(--border-hairline)',
                }}
              >
                <input
                  type="text"
                  value={noteInput}
                  onChange={(e) => setNoteInput(e.target.value)}
                  placeholder="Type a message..."
                  disabled={sendingNote}
                  className="flex-1 bg-transparent text-[14px] font-normal outline-none disabled:opacity-60"
                  style={{ color: 'var(--text-primary)' }}
                />
                <button
                  type="submit"
                  disabled={!noteInput.trim() || sendingNote}
                  className="p-1 rounded-[6px] disabled:opacity-30 cursor-pointer"
                  style={{ color: 'var(--accent)' }}
                  aria-label="Send message"
                >
                  <Send className="w-4 h-4" strokeWidth={1.5} />
                </button>
              </div>
            </form>
          </aside>
        </div>
      )}

      {/* ================================================================== */}
      {/* 6. SLIDE-OVER SETTINGS DRAWER                                      */}
      {/* ================================================================== */}
      {settingsOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/45"
          onClick={() => {
            setSettingsOpen(false);
            setConfirmClearHistory(false);
            setConfirmWipeMemory(false);
            setPendingNsfwConfirm(false);
            setSettingsError(null);
          }}
        >
          <aside
            className="w-full max-w-md h-full border-l flex flex-col overflow-hidden"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-hairline)',
            }}
            onClick={(e) => e.stopPropagation()}
            aria-label="Settings"
          >
            <div
              className="px-6 py-5 border-b flex items-center justify-between shrink-0"
              style={{ borderColor: 'var(--border-hairline)' }}
            >
              <h2 className="text-[16px] font-medium">Settings</h2>
              <button
                onClick={() => {
                  setSettingsOpen(false);
                  setConfirmClearHistory(false);
                  setConfirmWipeMemory(false);
                  setPendingNsfwConfirm(false);
                  setSettingsError(null);
                }}
                className="p-1.5 rounded-[6px] cursor-pointer"
                style={{ color: 'var(--text-muted)' }}
                aria-label="Close settings"
              >
                <X className="w-4 h-4" strokeWidth={1.5} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto px-6 py-6 space-y-8 flat-scroll">
              {/* Audio */}
              <section className="space-y-4">
                <h3
                  className="text-[12px] font-medium"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Audio
                </h3>

                <div className="space-y-1.5">
                  <label
                    className="block text-[12px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Microphone
                  </label>
                  <select
                    value={selectedMicId}
                    onChange={(e) => setSelectedMicId(e.target.value)}
                    className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    <option value="default">Default microphone</option>
                    {audioInputs.map((d, i) => (
                      <option key={d.deviceId || i} value={d.deviceId}>
                        {d.label || `Microphone ${i + 1}`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-1.5">
                  <label
                    className="block text-[12px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Speaker
                  </label>
                  <select
                    value={selectedSpeakerId}
                    onChange={(e) => setSelectedSpeakerId(e.target.value)}
                    className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--text-primary)',
                    }}
                  >
                    <option value="default">Default speaker</option>
                    {audioOutputs.map((d, i) => (
                      <option key={d.deviceId || i} value={d.deviceId}>
                        {d.label || `Speaker ${i + 1}`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-1.5">
                  <label
                    className="block text-[12px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Voice pace
                  </label>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        { id: 'unhurried', label: 'Unhurried' },
                        { id: 'natural', label: 'Natural' },
                        { id: 'brisk', label: 'Brisk' },
                      ] as const
                    ).map((opt) => {
                      const active = voicePace === opt.id;
                      return (
                        <button
                          key={opt.id}
                          onClick={() => setVoicePace(opt.id)}
                          className="py-2 rounded-[6px] border text-[12px] cursor-pointer"
                          style={{
                            backgroundColor: active
                              ? 'var(--bg-hover)'
                              : 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: active
                              ? 'var(--text-primary)'
                              : 'var(--text-muted)',
                          }}
                        >
                          <span className={active ? 'font-medium' : 'font-normal'}>
                            {opt.label}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="space-y-2">
                  <label
                    className="block text-[12px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Room sound
                  </label>
                  <div className="grid grid-cols-4 gap-1.5">
                    {ROOM_SOUNDS.map((sound) => {
                      const active = roomSound === sound.id;
                      return (
                        <button
                          key={sound.id}
                          onClick={() => setRoomSound(sound.id)}
                          className="py-2 rounded-[6px] border text-[12px] cursor-pointer"
                          style={{
                            backgroundColor: active
                              ? 'var(--bg-hover)'
                              : 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: active
                              ? 'var(--text-primary)'
                              : 'var(--text-muted)',
                          }}
                        >
                          <span className={active ? 'font-medium' : 'font-normal'}>
                            {sound.label}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  <div className="pt-1 flex items-center justify-between gap-3">
                    <span
                      className="text-[12px] font-normal"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Volume
                    </span>
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={roomVolume}
                      onChange={(e) => setRoomVolume(parseFloat(e.target.value))}
                      className="flex-1 cursor-pointer accent-[#C8644B]"
                    />
                    <span
                      className="text-[12px] font-normal w-8 text-right"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      {Math.round(roomVolume * 100)}%
                    </span>
                  </div>
                </div>
              </section>

              {/* Pacing */}
              <section
                className="pt-6 border-t space-y-4"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <h3
                  className="text-[12px] font-medium"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Pacing
                </h3>

                <div className="space-y-1.5">
                  <label
                    className="block text-[12px] font-normal"
                    style={{ color: 'var(--text-muted)' }}
                  >
                    Silence patience
                  </label>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        { id: 'short', label: 'Short' },
                        { id: 'normal', label: 'Normal' },
                        { id: 'patient', label: 'Patient' },
                      ] as const
                    ).map((opt) => {
                      const active = silencePatience === opt.id;
                      return (
                        <button
                          key={opt.id}
                          onClick={() => setSilencePatience(opt.id)}
                          className="py-2 rounded-[6px] border text-[12px] cursor-pointer"
                          style={{
                            backgroundColor: active
                              ? 'var(--bg-hover)'
                              : 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: active
                              ? 'var(--text-primary)'
                              : 'var(--text-muted)',
                          }}
                        >
                          <span className={active ? 'font-medium' : 'font-normal'}>
                            {opt.label}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="flex items-center justify-between gap-4">
                  <div>
                    <div className="text-[14px] font-normal">
                      Auto-dim for bedside
                    </div>
                    <div
                      className="text-[12px] font-normal"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Fade screen after 15s of inactivity
                    </div>
                  </div>
                  <button
                    onClick={() => setAutoDimBedside((v) => !v)}
                    className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                    style={{
                      backgroundColor: autoDimBedside
                        ? 'var(--bg-hover)'
                        : 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: autoDimBedside ? 'var(--accent)' : 'var(--text-muted)',
                    }}
                  >
                    {autoDimBedside ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-4">
                  <div>
                    <div className="text-[14px] font-normal">
                      Allow interruptions
                    </div>
                    <div
                      className="text-[12px] font-normal"
                      style={{ color: 'var(--text-muted)' }}
                    >
                      Speak over the voice to cut in naturally
                    </div>
                  </div>
                  <button
                    onClick={() => setAllowBargeIn((v) => !v)}
                    className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                    style={{
                      backgroundColor: allowBargeIn
                        ? 'var(--bg-hover)'
                        : 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: allowBargeIn ? 'var(--accent)' : 'var(--text-muted)',
                    }}
                  >
                    {allowBargeIn ? 'On' : 'Off'}
                  </button>
                </div>
              </section>

              {/* Privacy */}
              <section
                className="pt-6 border-t space-y-4"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <h3
                  className="text-[12px] font-medium"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Privacy
                </h3>

                <div className="flex items-center justify-between gap-4">
                  <div className="text-[14px] font-normal">
                    Remember details across calls
                  </div>
                  <button
                    onClick={() => setRememberDetails((v) => !v)}
                    className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                    style={{
                      backgroundColor: rememberDetails
                        ? 'var(--bg-hover)'
                        : 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: rememberDetails ? 'var(--accent)' : 'var(--text-muted)',
                    }}
                  >
                    {rememberDetails ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="flex items-center justify-between gap-4">
                  <div className="text-[14px] font-normal">
                    Incognito calls by default
                  </div>
                  <button
                    onClick={() => setIncognitoDefault((v) => !v)}
                    className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                    style={{
                      backgroundColor: incognitoDefault
                        ? 'var(--bg-hover)'
                        : 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: incognitoDefault ? 'var(--accent)' : 'var(--text-muted)',
                    }}
                  >
                    {incognitoDefault ? 'On' : 'Off'}
                  </button>
                </div>

                <div className="pt-1 grid grid-cols-2 gap-2">
                  <button
                    onClick={() => void handleClearHistory()}
                    className="py-2 px-3 rounded-[6px] border text-[12px] font-normal cursor-pointer"
                    style={{
                      backgroundColor: confirmClearHistory
                        ? 'var(--accent)'
                        : 'var(--bg-canvas)',
                      borderColor: confirmClearHistory
                        ? 'var(--accent)'
                        : 'var(--border-hairline)',
                      color: confirmClearHistory ? '#EDEAE4' : 'var(--text-muted)',
                    }}
                  >
                    {confirmClearHistory ? 'Confirm clear' : 'Clear call history'}
                  </button>

                  <button
                    onClick={() => void handleWipeMemory()}
                    className="py-2 px-3 rounded-[6px] border text-[12px] font-normal cursor-pointer"
                    style={{
                      backgroundColor: confirmWipeMemory
                        ? 'var(--accent)'
                        : 'var(--bg-canvas)',
                      borderColor: confirmWipeMemory
                        ? 'var(--accent)'
                        : 'var(--border-hairline)',
                      color: confirmWipeMemory ? '#EDEAE4' : 'var(--text-muted)',
                    }}
                  >
                    {confirmWipeMemory ? 'Confirm wipe' : 'Wipe memory'}
                  </button>
                </div>

                {settingsError && (
                  <p
                    role="alert"
                    className="text-[12px] font-normal"
                    style={{ color: 'var(--accent)' }}
                  >
                    {settingsError}
                  </p>
                )}
              </section>

              {/* Appearance */}
              <section
                className="pt-6 border-t space-y-3"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <h3
                  className="text-[12px] font-medium"
                  style={{ color: 'var(--text-muted)' }}
                >
                  Appearance
                </h3>

                <div className="grid grid-cols-2 gap-1.5">
                  {(
                    [
                      { id: 'dark', label: 'Late-night' },
                      { id: 'light', label: 'Daylight' },
                    ] as const
                  ).map((opt) => {
                    const active = theme === opt.id;
                    return (
                      <button
                        key={opt.id}
                        onClick={() => setTheme(opt.id)}
                        className="py-2 rounded-[6px] border text-[12px] cursor-pointer"
                        style={{
                          backgroundColor: active
                            ? 'var(--bg-hover)'
                            : 'var(--bg-canvas)',
                          borderColor: 'var(--border-hairline)',
                          color: active
                            ? 'var(--text-primary)'
                            : 'var(--text-muted)',
                        }}
                      >
                        <span className={active ? 'font-medium' : 'font-normal'}>
                          {opt.label}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* Experiments */}
              <section
                className="pt-6 border-t space-y-4"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <button
                  type="button"
                  onClick={() => setExperimentsOpen((v) => !v)}
                  className="w-full flex items-center justify-between rounded-[6px] py-1 text-left cursor-pointer"
                  style={{ color: 'var(--text-muted)' }}
                  aria-expanded={experimentsOpen}
                >
                  <span className="text-[12px] font-medium">Experiments</span>
                  {experimentsOpen ? (
                    <ChevronDown className="w-4 h-4" strokeWidth={1.5} />
                  ) : (
                    <ChevronRight className="w-4 h-4" strokeWidth={1.5} />
                  )}
                </button>

                {inCall && callSettingsDirty && (
                  <div
                    className="p-3 rounded-[6px] border flex items-center justify-between gap-3"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                    }}
                  >
                    <span
                      className="text-[12px] font-normal"
                      style={{ color: 'var(--text-primary)' }}
                    >
                      Restart call to apply changes
                    </span>
                    <button
                      type="button"
                      onClick={handleRestartCall}
                      className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                      style={{
                        backgroundColor: 'var(--accent)',
                        borderColor: 'var(--accent)',
                        color: '#EDEAE4',
                      }}
                    >
                      Restart call
                    </button>
                  </div>
                )}

                {experimentsOpen && (
                  <div className="space-y-5">
                    {/* Subsection A: Custom OpenAI-compatible endpoint */}
                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <label
                          className="block text-[12px] font-normal"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          Endpoint preset
                        </label>
                        <div className="grid grid-cols-4 gap-1.5">
                          {ENDPOINT_PRESETS.map((preset) => {
                            const normalizedCurrent = normalizeBaseUrl(experiments.base_url);
                            const isPresetUrl = ENDPOINT_PRESETS.some(
                              (p) => p.url && p.url === normalizedCurrent,
                            );
                            const active =
                              preset.id === 'custom'
                                ? Boolean(normalizedCurrent) && !isPresetUrl
                                : normalizedCurrent === preset.url;
                            return (
                              <button
                                key={preset.id}
                                type="button"
                                onClick={() => {
                                  if (preset.id === 'custom') {
                                    if (isPresetUrl) {
                                      updateLocalExperiments({ base_url: '' });
                                    }
                                    baseUrlInputRef.current?.focus();
                                    return;
                                  }
                                  void persistExperiments({ base_url: preset.url }, true);
                                  void refreshModels(preset.url, experiments.api_key);
                                }}
                                className="py-2 px-1 rounded-[6px] border text-[12px] cursor-pointer"
                                style={{
                                  backgroundColor: active
                                    ? 'var(--bg-hover)'
                                    : 'var(--bg-canvas)',
                                  borderColor: 'var(--border-hairline)',
                                  color: active
                                    ? 'var(--text-primary)'
                                    : 'var(--text-muted)',
                                }}
                              >
                                <span className={active ? 'font-medium' : 'font-normal'}>
                                  {preset.label}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="space-y-1.5">
                        <label
                          className="block text-[12px] font-normal"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          Base URL
                        </label>
                        <input
                          ref={baseUrlInputRef}
                          type="text"
                          value={experiments.base_url}
                          onChange={(e) => {
                            const val = e.target.value;
                            updateLocalExperiments({ base_url: val });
                          }}
                          onBlur={() => {
                            const normalized = normalizeBaseUrl(experiments.base_url);
                            if (normalized !== experiments.base_url) {
                              updateLocalExperiments({ base_url: normalized });
                            }
                            void persistExperiments({ base_url: normalized }, true);
                            if (normalized) {
                              void refreshModels(normalized, experiments.api_key);
                            } else {
                              setAvailableModels([]);
                              setModelsError(null);
                            }
                          }}
                          placeholder="http://127.0.0.1:11434/v1"
                          className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: 'var(--text-primary)',
                          }}
                        />
                        {(() => {
                          const privacy = classifyHostPrivacy(
                            normalizeBaseUrl(experiments.base_url),
                          );
                          if (privacy === 'local') {
                            return (
                              <p
                                className="text-[12px] font-normal"
                                style={{ color: 'var(--text-muted)' }}
                              >
                                Local network · Private
                              </p>
                            );
                          }
                          if (privacy === 'external') {
                            return (
                              <p
                                className="text-[12px] font-normal"
                                style={{ color: 'var(--accent)' }}
                              >
                                External URL detected — conversation text will leave this device
                              </p>
                            );
                          }
                          return null;
                        })()}
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <label
                            className="block text-[12px] font-normal"
                            style={{ color: 'var(--text-muted)' }}
                          >
                            Model
                          </label>
                          <button
                            type="button"
                            onClick={() =>
                              void refreshModels(experiments.base_url, experiments.api_key)
                            }
                            disabled={modelsLoading || !experiments.base_url.trim()}
                            className="px-2 py-1 rounded-[6px] border text-[12px] font-normal cursor-pointer disabled:opacity-50"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              borderColor: 'var(--border-hairline)',
                              color: 'var(--text-muted)',
                            }}
                          >
                            {modelsLoading ? 'Loading...' : 'Refresh'}
                          </button>
                        </div>

                        {availableModels.length > 0 && (
                          <select
                            value={
                              availableModels.includes(experiments.model)
                                ? experiments.model
                                : ''
                            }
                            onChange={(e) => {
                              void persistExperiments({ model: e.target.value }, true);
                            }}
                            className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none cursor-pointer"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              borderColor: 'var(--border-hairline)',
                              color: 'var(--text-primary)',
                            }}
                          >
                            <option value="">Select a model</option>
                            {availableModels.map((modelId) => (
                              <option key={modelId} value={modelId}>
                                {modelId}
                              </option>
                            ))}
                          </select>
                        )}

                        <input
                          type="text"
                          value={experiments.model}
                          onChange={(e) => {
                            const val = e.target.value;
                            updateLocalExperiments({ model: val });
                          }}
                          onBlur={() => {
                            void persistExperiments(
                              { model: experiments.model.trim() },
                              true,
                            );
                          }}
                          placeholder="Manual model ID (e.g. llama3.2:latest)"
                          className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: 'var(--text-primary)',
                          }}
                        />
                        {modelsError && (
                          <p
                            className="text-[12px] font-normal"
                            style={{ color: 'var(--text-muted)' }}
                          >
                            {modelsError}
                          </p>
                        )}
                      </div>

                      <div className="space-y-1.5">
                        <label
                          className="block text-[12px] font-normal"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          API key (optional)
                        </label>
                        <input
                          type="password"
                          value={experiments.api_key}
                          onChange={(e) => {
                            const val = e.target.value;
                            updateLocalExperiments({ api_key: val });
                          }}
                          onBlur={() => {
                            void persistExperiments({ api_key: experiments.api_key }, true);
                          }}
                          placeholder="Leave blank for local servers"
                          className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: 'var(--text-primary)',
                          }}
                        />
                      </div>

                      <div className="flex items-center justify-between gap-3 pt-1">
                        <button
                          type="button"
                          onClick={() => void handleTestConnection()}
                          disabled={testLoading}
                          className="px-3 py-2 rounded-[6px] border text-[12px] font-medium cursor-pointer disabled:opacity-50"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: 'var(--text-primary)',
                          }}
                        >
                          {testLoading ? 'Testing...' : 'Test connection'}
                        </button>

                        {testResult?.ok && (
                          <span
                            className="text-[12px] font-normal"
                            style={{ color: 'var(--text-muted)' }}
                          >
                            {testResult.ttft_ms !== null
                              ? `Connected · ${testResult.ttft_ms} ms`
                              : 'Connected'}
                          </span>
                        )}
                        {testError && (
                          <span
                            className="text-[12px] font-normal text-right"
                            style={{ color: 'var(--accent)' }}
                          >
                            {testError}
                          </span>
                        )}
                      </div>
                    </div>

                    {/* Subsection B: Unfiltered mode */}
                    <div
                      className="pt-5 border-t space-y-4"
                      style={{ borderColor: 'var(--border-hairline)' }}
                    >
                      <div className="flex items-center justify-between gap-4">
                        <div>
                          <div className="text-[14px] font-normal">Unfiltered mode</div>
                          <div
                            className="text-[12px] font-normal"
                            style={{ color: 'var(--text-muted)' }}
                          >
                            Uses an uncensored system prompt
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            if (experiments.nsfw_enabled) {
                              setPendingNsfwConfirm(false);
                              void persistExperiments({ nsfw_enabled: false }, true);
                              return;
                            }
                            if (!experiments.nsfw_confirmed) {
                              setPendingNsfwConfirm(true);
                              return;
                            }
                            void persistExperiments({ nsfw_enabled: true }, true);
                          }}
                          className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                          style={{
                            backgroundColor: experiments.nsfw_enabled
                              ? 'var(--bg-hover)'
                              : 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: experiments.nsfw_enabled
                              ? 'var(--accent)'
                              : 'var(--text-muted)',
                          }}
                        >
                          {experiments.nsfw_enabled ? 'On' : 'Off'}
                        </button>
                      </div>

                      {pendingNsfwConfirm && !experiments.nsfw_confirmed && (
                        <div
                          className="p-3 rounded-[6px] border space-y-2.5"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                          }}
                        >
                          <p
                            className="text-[12px] font-normal"
                            style={{ color: 'var(--text-primary)' }}
                          >
                            18+ only · Replaces the persona's full system prompt.
                          </p>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => {
                                setPendingNsfwConfirm(false);
                                void persistExperiments(
                                  { nsfw_confirmed: true, nsfw_enabled: true },
                                  true,
                                );
                              }}
                              className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer"
                              style={{
                                backgroundColor: 'var(--accent)',
                                borderColor: 'var(--accent)',
                                color: '#EDEAE4',
                              }}
                            >
                              Confirm
                            </button>
                            <button
                              type="button"
                              onClick={() => setPendingNsfwConfirm(false)}
                              className="px-3 py-1.5 rounded-[6px] border text-[12px] font-normal cursor-pointer"
                              style={{
                                backgroundColor: 'var(--bg-surface)',
                                borderColor: 'var(--border-hairline)',
                                color: 'var(--text-muted)',
                              }}
                            >
                              Cancel
                            </button>
                          </div>
                        </div>
                      )}

                      <div className="space-y-1.5">
                        <label
                          className="block text-[12px] font-normal"
                          style={{ color: 'var(--text-muted)' }}
                        >
                          Unfiltered model override
                        </label>
                        {availableModels.length > 0 && (
                          <select
                            value={
                              availableModels.includes(experiments.nsfw_model_override)
                                ? experiments.nsfw_model_override
                                : ''
                            }
                            onChange={(e) => {
                              void persistExperiments(
                                { nsfw_model_override: e.target.value },
                                true,
                              );
                            }}
                            className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none cursor-pointer"
                            style={{
                              backgroundColor: 'var(--bg-canvas)',
                              borderColor: 'var(--border-hairline)',
                              color: 'var(--text-primary)',
                            }}
                          >
                            <option value="">Use default model</option>
                            {availableModels.map((modelId) => (
                              <option key={modelId} value={modelId}>
                                {modelId}
                              </option>
                            ))}
                          </select>
                        )}
                        <input
                          type="text"
                          value={experiments.nsfw_model_override}
                          onChange={(e) => {
                            const val = e.target.value;
                            updateLocalExperiments({
                              nsfw_model_override: val,
                            });
                          }}
                          onBlur={() => {
                            void persistExperiments(
                              {
                                nsfw_model_override:
                                  experiments.nsfw_model_override.trim(),
                              },
                              true,
                            );
                          }}
                          placeholder="Optional model ID override"
                          className="w-full px-3 py-2 rounded-[6px] border text-[14px] font-normal outline-none"
                          style={{
                            backgroundColor: 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: 'var(--text-primary)',
                          }}
                        />
                        {experiments.nsfw_enabled &&
                          !experiments.nsfw_model_override.trim() && (
                            <p
                              className="text-[12px] font-normal"
                              style={{ color: 'var(--text-muted)' }}
                            >
                              Standard aligned models may refuse unfiltered prompts.
                            </p>
                          )}
                      </div>

                      <div className="flex items-center justify-between gap-4">
                        <div className="text-[14px] font-normal">
                          Don't save calls to Past calls
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            void persistExperiments({
                              ephemeral_no_history: !experiments.ephemeral_no_history,
                            })
                          }
                          className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                          style={{
                            backgroundColor: experiments.ephemeral_no_history
                              ? 'var(--bg-hover)'
                              : 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: experiments.ephemeral_no_history
                              ? 'var(--accent)'
                              : 'var(--text-muted)',
                          }}
                        >
                          {experiments.ephemeral_no_history ? 'On' : 'Off'}
                        </button>
                      </div>

                      <div className="flex items-center justify-between gap-4">
                        <div className="text-[14px] font-normal">
                          Pause Memory writes
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            void persistExperiments({
                              pause_memory_writes: !experiments.pause_memory_writes,
                            })
                          }
                          className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer shrink-0"
                          style={{
                            backgroundColor: experiments.pause_memory_writes
                              ? 'var(--bg-hover)'
                              : 'var(--bg-canvas)',
                            borderColor: 'var(--border-hairline)',
                            color: experiments.pause_memory_writes
                              ? 'var(--accent)'
                              : 'var(--text-muted)',
                          }}
                        >
                          {experiments.pause_memory_writes ? 'On' : 'Off'}
                        </button>
                      </div>

                      {/* Collapsible Edit system prompt */}
                      <div className="space-y-3 pt-1">
                        <button
                          type="button"
                          onClick={() => {
                            setPromptEditorOpen((prev) => {
                              const next = !prev;
                              if (next) {
                                setPromptPersonaId(activePersona.id);
                              }
                              return next;
                            });
                          }}
                          className="w-full flex items-center justify-between rounded-[6px] py-1 text-left cursor-pointer"
                          style={{ color: 'var(--text-muted)' }}
                          aria-expanded={promptEditorOpen}
                        >
                          <span className="text-[12px] font-medium">
                            Edit system prompt
                          </span>
                          {promptEditorOpen ? (
                            <ChevronDown className="w-4 h-4" strokeWidth={1.5} />
                          ) : (
                            <ChevronRight className="w-4 h-4" strokeWidth={1.5} />
                          )}
                        </button>

                        {promptEditorOpen && (
                          <div className="space-y-3">
                            <div className="grid grid-cols-3 gap-1.5">
                              {PERSONAS.map((p) => {
                                const active = promptPersonaId === p.id;
                                return (
                                  <button
                                    key={p.id}
                                    type="button"
                                    onClick={() => setPromptPersonaId(p.id)}
                                    className="py-1.5 rounded-[6px] border text-[12px] cursor-pointer"
                                    style={{
                                      backgroundColor: active
                                        ? 'var(--bg-hover)'
                                        : 'var(--bg-canvas)',
                                      borderColor: 'var(--border-hairline)',
                                      color: active
                                        ? 'var(--text-primary)'
                                        : 'var(--text-muted)',
                                    }}
                                  >
                                    <span className={active ? 'font-medium' : 'font-normal'}>
                                      {p.name}
                                    </span>
                                  </button>
                                );
                              })}
                            </div>

                            <textarea
                              rows={6}
                              value={promptDraft}
                              onChange={(e) => {
                                setPromptDraft(e.target.value);
                                setPromptStatus(null);
                              }}
                              disabled={promptLoading}
                              placeholder={
                                promptLoading
                                  ? 'Loading prompt...'
                                  : 'Enter system prompt...'
                              }
                              className="w-full px-3 py-2 rounded-[6px] border text-[12px] font-normal outline-none resize-y"
                              style={{
                                backgroundColor: 'var(--bg-canvas)',
                                borderColor: 'var(--border-hairline)',
                                color: 'var(--text-primary)',
                              }}
                            />

                            <div className="flex items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => void handleSavePrompt()}
                                  disabled={promptSaving || promptLoading}
                                  className="px-3 py-1.5 rounded-[6px] border text-[12px] font-medium cursor-pointer disabled:opacity-50"
                                  style={{
                                    backgroundColor: 'var(--bg-canvas)',
                                    borderColor: 'var(--border-hairline)',
                                    color: 'var(--text-primary)',
                                  }}
                                >
                                  {promptSaving ? 'Saving...' : 'Save prompt'}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => void handleResetPrompt()}
                                  disabled={
                                    promptSaving ||
                                    promptLoading ||
                                    !promptBundle?.custom_nsfw_override
                                  }
                                  className="px-3 py-1.5 rounded-[6px] border text-[12px] font-normal cursor-pointer disabled:opacity-50"
                                  style={{
                                    backgroundColor: 'var(--bg-canvas)',
                                    borderColor: 'var(--border-hairline)',
                                    color: 'var(--text-muted)',
                                  }}
                                >
                                  Reset to default
                                </button>
                              </div>

                              {promptStatus && (
                                <span
                                  className="text-[12px] font-normal"
                                  style={{ color: 'var(--text-muted)' }}
                                >
                                  {promptStatus}
                                </span>
                              )}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Subsection C: Speech-to-text engine */}
                    <div
                      className="pt-5 border-t space-y-2"
                      style={{ borderColor: 'var(--border-hairline)' }}
                    >
                      <label
                        className="block text-[12px] font-normal"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        Speech-to-text engine
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {(
                          [
                            { id: 'whisper', label: 'Whisper' },
                            { id: 'parakeet', label: 'Parakeet TDT' },
                          ] as const
                        ).map((opt) => {
                          const active = experiments.stt_engine === opt.id;
                          return (
                            <button
                              key={opt.id}
                              type="button"
                              disabled={sttSwitching}
                              aria-pressed={active}
                              onClick={() => void handleSttEngineChange(opt.id)}
                              className="py-2 rounded-[6px] border text-[12px] cursor-pointer disabled:opacity-50"
                              style={{
                                backgroundColor: active
                                  ? 'var(--bg-hover)'
                                  : 'var(--bg-canvas)',
                                borderColor: 'var(--border-hairline)',
                                color: active
                                  ? 'var(--text-primary)'
                                  : 'var(--text-muted)',
                              }}
                            >
                              <span className={active ? 'font-medium' : 'font-normal'}>
                                {opt.label}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                      <p
                        className="text-[12px] font-normal"
                        style={{ color: 'var(--text-muted)' }}
                      >
                        {sttSwitching
                          ? sttSwitchingTarget === 'parakeet'
                            ? 'Loading Parakeet TDT...'
                            : 'Loading Whisper...'
                          : experiments.stt_engine === 'parakeet'
                            ? 'ONNX int8 · Faster on CPU, English-only'
                            : 'Default · Multilingual'}
                      </p>
                      {sttError && (
                        <p
                          role="alert"
                          className="text-[12px] font-normal"
                          style={{ color: 'var(--accent)' }}
                        >
                          {sttError}
                        </p>
                      )}
                    </div>

                    {experimentsError && (
                      <p
                        role="alert"
                        className="text-[12px] font-normal"
                        style={{ color: 'var(--accent)' }}
                      >
                        {experimentsError}
                      </p>
                    )}
                  </div>
                )}
              </section>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
