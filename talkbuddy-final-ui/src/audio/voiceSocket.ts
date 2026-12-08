export type AgentState = 'LISTENING' | 'THINKING' | 'SPEAKING';
export type VadState = 'speech_start' | 'speech_end' | 'silence';

export interface AnalyserRef {
  current: AnalyserNode | null;
}

export interface VoiceSessionInfo {
  session_id: string;
  voice: string;
}

export interface VoiceVadInfo {
  state: VadState;
  probability: number;
}

export interface VoiceServerError {
  code: string;
  message: string;
}

export interface VoiceCallCallbacks {
  onSession?: (info: VoiceSessionInfo) => void;
  onAgentState?: (state: AgentState) => void;
  onVadState?: (info: VoiceVadInfo) => void;
  onTranscript?: (text: string) => void;
  onLlmChunk?: (token: string) => void;
  onTurnEnd?: () => void;
  onInterrupted?: () => void;
  onError?: (error: VoiceServerError | Error) => void;
  onClose?: (event: CloseEvent) => void;
}

export interface VoiceCallInitOptions extends VoiceCallCallbacks {
  sessionId?: string;
  userId?: string;
  personaId?: string;
  personaName?: string;
  voice?: string;
  systemPrompt?: string;
  ttsSpeed?: number;
  vadMinSilenceMs?: number;
  allowBargeIn?: boolean;
  rememberDetails?: boolean;
  incognito?: boolean;
  openingText?: string;
  resumeFromSessionId?: string;
  selectedMicId?: string;
  selectedSpeakerId?: string;
  muted?: boolean;
}

type WebkitWindow = Window & {
  webkitAudioContext?: typeof AudioContext;
};

type SinkCapableAudioContext = AudioContext & {
  setSinkId?: (sinkId: string) => Promise<void>;
};

const INPUT_SAMPLE_RATE = 16000;
const OUTPUT_SAMPLE_RATE = 24000;
const VAD_FRAME_SAMPLES = 512;

function getAudioContextConstructor(): typeof AudioContext {
  const AudioCtx = window.AudioContext || (window as WebkitWindow).webkitAudioContext;
  if (!AudioCtx) {
    throw new Error('Web Audio API is not supported in this browser');
  }
  return AudioCtx;
}

export class VoiceCallSession {
  readonly micAnalyserRef: AnalyserRef = { current: null };
  readonly playbackAnalyserRef: AnalyserRef = { current: null };

  private ws: WebSocket | null = null;
  private callbacks: VoiceCallCallbacks;

  private micStream: MediaStream | null = null;
  private micCtx: AudioContext | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micProcessor: ScriptProcessorNode | null = null;
  private micMuteGain: GainNode | null = null;

  private playbackCtx: AudioContext | null = null;
  private scheduledSources = new Set<AudioBufferSourceNode>();
  private nextPlaybackTime = 0;

  private resampleRemainder: Float32Array = new Float32Array(0);
  private resamplePos = 0;
  private frameBuffer = new Float32Array(VAD_FRAME_SAMPLES);
  private frameOffset = 0;

  private sessionId: string | null = null;
  private sessionReady = false;
  private muted = false;
  private disposed = false;
  private connectGeneration = 0;

  constructor(callbacks: VoiceCallCallbacks = {}) {
    this.callbacks = callbacks;
  }

  get currentSessionId(): string | null {
    return this.sessionId;
  }

  get isMuted(): boolean {
    return this.muted;
  }

  async connect(initOptions: VoiceCallInitOptions = {}): Promise<void> {
    this.disconnect();
    const gen = ++this.connectGeneration;
    this.disposed = false;
    this.sessionReady = false;
    this.muted = Boolean(initOptions.muted);

    this.callbacks = {
      onSession: initOptions.onSession ?? this.callbacks.onSession,
      onAgentState: initOptions.onAgentState ?? this.callbacks.onAgentState,
      onVadState: initOptions.onVadState ?? this.callbacks.onVadState,
      onTranscript: initOptions.onTranscript ?? this.callbacks.onTranscript,
      onLlmChunk: initOptions.onLlmChunk ?? this.callbacks.onLlmChunk,
      onTurnEnd: initOptions.onTurnEnd ?? this.callbacks.onTurnEnd,
      onInterrupted: initOptions.onInterrupted ?? this.callbacks.onInterrupted,
      onError: initOptions.onError ?? this.callbacks.onError,
      onClose: initOptions.onClose ?? this.callbacks.onClose,
    };

    await this.setupPlaybackAudio(gen, initOptions.selectedSpeakerId);
    if (gen !== this.connectGeneration || this.disposed) return;

    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${wsProtocol}//${window.location.host}/api/v1/voice/stream`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    ws.onopen = () => {
      if (gen !== this.connectGeneration || this.disposed || this.ws !== ws) return;

      const initPayload: Record<string, unknown> = {
        type: 'init',
        user_id: initOptions.userId ?? 'default_user',
        allow_barge_in: initOptions.allowBargeIn ?? true,
        remember_details: initOptions.rememberDetails ?? true,
        incognito: initOptions.incognito ?? false,
      };

      if (initOptions.sessionId) initPayload.session_id = initOptions.sessionId;
      if (initOptions.personaId) initPayload.persona_id = initOptions.personaId;
      if (initOptions.personaName) initPayload.persona_name = initOptions.personaName;
      if (initOptions.voice) initPayload.voice = initOptions.voice;
      if (initOptions.systemPrompt) initPayload.system_prompt = initOptions.systemPrompt;
      if (initOptions.ttsSpeed !== undefined) initPayload.tts_speed = initOptions.ttsSpeed;
      if (initOptions.vadMinSilenceMs !== undefined) {
        initPayload.vad_min_silence_ms = initOptions.vadMinSilenceMs;
      }
      if (initOptions.openingText) initPayload.opening_text = initOptions.openingText;
      if (initOptions.resumeFromSessionId) {
        initPayload.resume_from_session_id = initOptions.resumeFromSessionId;
      }

      ws.send(JSON.stringify(initPayload));
    };

    ws.onmessage = async (event: MessageEvent) => {
      if (gen !== this.connectGeneration || this.disposed || this.ws !== ws) return;

      if (event.data instanceof ArrayBuffer) {
        this.handleIncomingAudio(event.data);
        return;
      }

      if (event.data instanceof Blob) {
        const buf = await event.data.arrayBuffer();
        if (gen === this.connectGeneration && !this.disposed && this.ws === ws) {
          this.handleIncomingAudio(buf);
        }
        return;
      }

      if (typeof event.data === 'string') {
        this.handleServerJson(event.data);
      }
    };

    ws.onerror = () => {
      if (gen !== this.connectGeneration || this.disposed || this.ws !== ws) return;
      this.callbacks.onError?.(new Error('WebSocket connection error'));
    };

    ws.onclose = (event: CloseEvent) => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.sessionReady = false;
      this.stopMicCapture();
      this.stopScheduledPlayback();
      if (gen === this.connectGeneration && !this.disposed) {
        this.callbacks.onClose?.(event);
      }
    };

    await this.setupMicCapture(gen, initOptions.selectedMicId);
    if (gen !== this.connectGeneration || this.disposed) return;
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (muted) {
      this.frameOffset = 0;
      this.resampleRemainder = new Float32Array(0);
      this.resamplePos = 0;
    }
  }

  interrupt(): void {
    this.stopScheduledPlayback();
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'interrupt' }));
    }
  }

  disconnect(): void {
    this.connectGeneration++;
    this.disposed = true;
    this.sessionReady = false;

    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onopen = null;
      ws.onmessage = null;
      ws.onerror = null;
      ws.onclose = null;
      try {
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close();
        }
      } catch {
        // Ignore close errors during teardown
      }
    }

    this.stopMicCapture();
    this.stopPlaybackAudio();
  }

  private async setupPlaybackAudio(gen: number, selectedSpeakerId?: string): Promise<void> {
    const AudioCtx = getAudioContextConstructor();
    let ctx: AudioContext;
    try {
      ctx = new AudioCtx({ sampleRate: OUTPUT_SAMPLE_RATE });
    } catch {
      ctx = new AudioCtx();
    }

    if (gen !== this.connectGeneration || this.disposed) {
      try {
        await ctx.close();
      } catch {
        // Ignore
      }
      return;
    }

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.8;
    analyser.connect(ctx.destination);

    this.playbackCtx = ctx;
    this.playbackAnalyserRef.current = analyser;
    this.nextPlaybackTime = 0;

    if (selectedSpeakerId && selectedSpeakerId !== 'default') {
      const sinkCtx = ctx as SinkCapableAudioContext;
      if (typeof sinkCtx.setSinkId === 'function') {
        try {
          await sinkCtx.setSinkId(selectedSpeakerId);
        } catch {
          // Fallback to default output if selected speaker ID is unavailable
        }
      }
    }

    if (gen !== this.connectGeneration || this.disposed) {
      if (this.playbackCtx === ctx) {
        this.stopPlaybackAudio();
      } else {
        try {
          await ctx.close();
        } catch {
          // Ignore
        }
      }
      return;
    }

    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
  }

  private async setupMicCapture(gen: number, selectedMicId?: string): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      if (gen !== this.connectGeneration || this.disposed) return;
      this.callbacks.onError?.({
        code: 'MIC_UNAVAILABLE',
        message: 'Microphone access is unavailable in this browser',
      });
      this.disconnect();
      return;
    }

    const baseAudioConstraints: MediaTrackConstraints = {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    };

    let stream: MediaStream;
    try {
      const constraints: MediaStreamConstraints =
        selectedMicId && selectedMicId !== 'default'
          ? { audio: { ...baseAudioConstraints, deviceId: { exact: selectedMicId } } }
          : { audio: baseAudioConstraints };
      stream = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
      if (gen !== this.connectGeneration || this.disposed) return;

      if (selectedMicId && selectedMicId !== 'default') {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints });
        } catch (fallbackErr) {
          if (gen !== this.connectGeneration || this.disposed) return;
          this.callbacks.onError?.(
            fallbackErr instanceof Error ? fallbackErr : new Error('Microphone permission denied'),
          );
          this.disconnect();
          return;
        }
      } else {
        this.callbacks.onError?.(
          err instanceof Error ? err : new Error('Microphone permission denied'),
        );
        this.disconnect();
        return;
      }
    }

    if (gen !== this.connectGeneration || this.disposed) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }

    const AudioCtx = getAudioContextConstructor();
    let micCtx: AudioContext;
    try {
      micCtx = new AudioCtx({ sampleRate: INPUT_SAMPLE_RATE });
    } catch {
      micCtx = new AudioCtx();
    }

    if (gen !== this.connectGeneration || this.disposed) {
      stream.getTracks().forEach((track) => track.stop());
      try {
        await micCtx.close();
      } catch {
        // Ignore
      }
      return;
    }

    if (micCtx.state === 'suspended') {
      micCtx.resume().catch(() => {});
    }

    const source = micCtx.createMediaStreamSource(stream);
    const analyser = micCtx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.8;

    const bufferSize = micCtx.sampleRate === INPUT_SAMPLE_RATE ? VAD_FRAME_SAMPLES : 1024;
    const processor = micCtx.createScriptProcessor(bufferSize, 1, 1);
    const muteGain = micCtx.createGain();
    muteGain.gain.value = 0;

    processor.onaudioprocess = (event: AudioProcessingEvent) => {
      if (gen !== this.connectGeneration || this.disposed || this.muted || !this.sessionReady) {
        return;
      }
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;

      const input = event.inputBuffer.getChannelData(0);
      this.processMicSamples(input, micCtx.sampleRate);
    };

    source.connect(analyser);
    source.connect(processor);
    processor.connect(muteGain);
    muteGain.connect(micCtx.destination);

    this.micStream = stream;
    this.micCtx = micCtx;
    this.micSource = source;
    this.micProcessor = processor;
    this.micMuteGain = muteGain;
    this.micAnalyserRef.current = analyser;
    this.frameOffset = 0;
    this.resampleRemainder = new Float32Array(0);
    this.resamplePos = 0;
  }

  private processMicSamples(input: Float32Array, inputSampleRate: number): void {
    if (inputSampleRate === INPUT_SAMPLE_RATE) {
      this.enqueueAndSendFrames(input);
      return;
    }

    const prevLen = this.resampleRemainder.length;
    const combined = new Float32Array(prevLen + input.length);
    if (prevLen > 0) {
      combined.set(this.resampleRemainder, 0);
    }
    combined.set(input, prevLen);

    const ratio = inputSampleRate / INPUT_SAMPLE_RATE;
    const estimatedOut = Math.ceil((combined.length - this.resamplePos) / ratio);
    if (estimatedOut <= 0) {
      this.resampleRemainder = combined;
      return;
    }

    const resampled = new Float32Array(estimatedOut);
    let outIdx = 0;
    let pos = this.resamplePos;

    while (pos + 1 < combined.length && outIdx < resampled.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      resampled[outIdx++] = combined[idx] + frac * (combined[idx + 1] - combined[idx]);
      pos += ratio;
    }

    const consumedIdx = Math.min(Math.floor(pos), combined.length);
    this.resampleRemainder = combined.slice(consumedIdx);
    this.resamplePos = pos - consumedIdx;

    if (outIdx > 0) {
      this.enqueueAndSendFrames(resampled.subarray(0, outIdx));
    }
  }

  private enqueueAndSendFrames(samples: Float32Array): void {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN || this.muted || !this.sessionReady) return;

    let readIdx = 0;
    while (readIdx < samples.length) {
      const needed = VAD_FRAME_SAMPLES - this.frameOffset;
      const toCopy = Math.min(needed, samples.length - readIdx);
      this.frameBuffer.set(samples.subarray(readIdx, readIdx + toCopy), this.frameOffset);
      this.frameOffset += toCopy;
      readIdx += toCopy;

      if (this.frameOffset === VAD_FRAME_SAMPLES) {
        const pcm16 = new Int16Array(VAD_FRAME_SAMPLES);
        for (let i = 0; i < VAD_FRAME_SAMPLES; i++) {
          const clamped = Math.max(-1, Math.min(1, this.frameBuffer[i]));
          pcm16[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
        }
        ws.send(pcm16.buffer);
        this.frameOffset = 0;
      }
    }
  }

  private handleIncomingAudio(buffer: ArrayBuffer): void {
    const ctx = this.playbackCtx;
    const analyser = this.playbackAnalyserRef.current;
    if (!ctx || !analyser || buffer.byteLength < 2) return;

    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }

    const sampleCount = Math.floor(buffer.byteLength / 2);
    const pcm16 = new Int16Array(buffer, 0, sampleCount);
    const float32 = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      float32[i] = pcm16[i] / 32768.0;
    }

    const audioBuffer = ctx.createBuffer(1, sampleCount, OUTPUT_SAMPLE_RATE);
    audioBuffer.copyToChannel(float32, 0);

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(analyser);

    const now = ctx.currentTime;
    if (this.nextPlaybackTime < now) {
      this.nextPlaybackTime = now + 0.02;
    }

    const startTime = this.nextPlaybackTime;
    this.nextPlaybackTime = startTime + audioBuffer.duration;

    this.scheduledSources.add(source);
    source.onended = () => {
      this.scheduledSources.delete(source);
    };

    source.start(startTime);
  }

  private handleServerJson(raw: string): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw) as Record<string, unknown>;
    } catch {
      return;
    }

    switch (msg.type) {
      case 'session':
        this.sessionId = typeof msg.session_id === 'string' ? msg.session_id : null;
        this.sessionReady = true;
        this.callbacks.onSession?.({
          session_id: String(msg.session_id ?? ''),
          voice: String(msg.voice ?? ''),
        });
        break;
      case 'agent_state':
        if (msg.state === 'LISTENING' || msg.state === 'THINKING' || msg.state === 'SPEAKING') {
          this.callbacks.onAgentState?.(msg.state);
        }
        break;
      case 'vad_state':
        if (
          msg.state === 'speech_start' ||
          msg.state === 'speech_end' ||
          msg.state === 'silence'
        ) {
          this.callbacks.onVadState?.({
            state: msg.state,
            probability: typeof msg.probability === 'number' ? msg.probability : 0,
          });
        }
        break;
      case 'transcript':
        this.callbacks.onTranscript?.(String(msg.text ?? ''));
        break;
      case 'llm_chunk':
        this.callbacks.onLlmChunk?.(String(msg.token ?? ''));
        break;
      case 'turn_end':
        this.callbacks.onTurnEnd?.();
        break;
      case 'interrupted':
        this.stopScheduledPlayback();
        this.callbacks.onInterrupted?.();
        break;
      case 'error':
        this.callbacks.onError?.({
          code: String(msg.code ?? 'SERVER_ERROR'),
          message: String(msg.message ?? 'Unknown server error'),
        });
        break;
      default:
        break;
    }
  }

  private stopScheduledPlayback(): void {
    this.scheduledSources.forEach((source) => {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Ignore already-stopped sources
      }
      try {
        source.disconnect();
      } catch {
        // Ignore disconnect errors
      }
    });
    this.scheduledSources.clear();
    this.nextPlaybackTime = 0;
  }

  private stopMicCapture(): void {
    if (this.micProcessor) {
      this.micProcessor.onaudioprocess = null;
      try {
        this.micProcessor.disconnect();
      } catch {
        // Ignore
      }
      this.micProcessor = null;
    }
    if (this.micSource) {
      try {
        this.micSource.disconnect();
      } catch {
        // Ignore
      }
      this.micSource = null;
    }
    if (this.micMuteGain) {
      try {
        this.micMuteGain.disconnect();
      } catch {
        // Ignore
      }
      this.micMuteGain = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((track) => track.stop());
      this.micStream = null;
    }
    if (this.micCtx) {
      try {
        this.micCtx.close();
      } catch {
        // Ignore
      }
      this.micCtx = null;
    }
    this.micAnalyserRef.current = null;
    this.frameOffset = 0;
    this.resampleRemainder = new Float32Array(0);
    this.resamplePos = 0;
  }

  private stopPlaybackAudio(): void {
    this.stopScheduledPlayback();
    if (this.playbackCtx) {
      try {
        this.playbackCtx.close();
      } catch {
        // Ignore
      }
      this.playbackCtx = null;
    }
    this.playbackAnalyserRef.current = null;
  }
}
