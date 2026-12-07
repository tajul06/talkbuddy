const API_BASE = '/api/v1';
const API_ROOT = '/api';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

export interface HealthModels {
  vad: string;
  stt: string;
  llm: string;
  tts: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  gpu_backend: string;
  models: HealthModels;
  llm_server_reachable: boolean;
  active_sessions: number;
}

export interface TextChatResponse {
  session_id: string;
  user_message: string;
  assistant_message: string;
  audio_included: boolean;
}

export interface MemoryFact {
  id: number;
  user_id: string;
  fact_text: string;
  category: string;
  confidence: number;
  source_session_id?: string | null;
  created_at: number;
  updated_at: number;
}

export interface PastSessionMessage {
  role: string;
  content: string;
  timestamp: number;
}

export interface PastSession {
  session_id: string;
  persona_id?: string | null;
  persona_name?: string | null;
  created_at: number;
  ended_at?: number | null;
  duration_seconds: number;
  summary_text?: string | null;
  topics: Record<string, unknown>;
  transcript: PastSessionMessage[];
}

export interface DeleteFactResponse {
  status: string;
  fact_id: number;
}

export interface WipeFactsResponse {
  status: string;
  user_id: string;
}

export interface ClearHistoryResponse {
  status: string;
  user_id: string;
}

export type SttEngine = 'whisper' | 'parakeet';

export interface ExperimentsSettings {
  base_url: string;
  api_key: string;
  model: string;
  nsfw_enabled: boolean;
  nsfw_confirmed: boolean;
  nsfw_model_override: string;
  ephemeral_no_history: boolean;
  pause_memory_writes: boolean;
  stt_engine: SttEngine;
}

export interface SttEngineResponse {
  engine: SttEngine;
  switched: boolean;
  load_ms: number;
}

export interface PromptBundle {
  default_prompt: string;
  nsfw_default_prompt: string;
  custom_nsfw_override: string | null;
  active_nsfw_prompt: string;
}

export interface LlmTestResponse {
  ok: boolean;
  ttft_ms: number | null;
  error: string | null;
}

async function requestWithBase<T>(base: string, path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(`${base}${path}`, {
    ...init,
    headers,
  });

  const rawText = await response.text();
  let parsed: unknown = null;
  if (rawText) {
    try {
      parsed = JSON.parse(rawText);
    } catch {
      parsed = rawText;
    }
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (parsed && typeof parsed === 'object' && 'detail' in parsed) {
      const detailVal = (parsed as { detail: unknown }).detail;
      message = typeof detailVal === 'string' ? detailVal : JSON.stringify(detailVal);
    } else if (typeof parsed === 'string' && parsed.trim()) {
      message = parsed;
    }
    throw new ApiError(response.status, message, parsed);
  }

  if (parsed === null) {
    throw new ApiError(response.status, 'Empty JSON response from server');
  }

  return parsed as T;
}

function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  return requestWithBase<T>(API_BASE, path, init);
}

function requestApiJson<T>(path: string, init?: RequestInit): Promise<T> {
  return requestWithBase<T>(API_ROOT, path, init);
}

export const apiClient = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/health');
  },

  sendTextChat(
    sessionId: string | null | undefined,
    message: string,
    voice?: string,
  ): Promise<TextChatResponse> {
    const body: Record<string, unknown> = { message };
    if (sessionId) body.session_id = sessionId;
    if (voice) body.voice = voice;

    return requestJson<TextChatResponse>('/text/chat', {
      method: 'POST',
      body: JSON.stringify(body),
    });
  },

  listFacts(userId = 'default_user'): Promise<MemoryFact[]> {
    const params = new URLSearchParams({ user_id: userId });
    return requestJson<MemoryFact[]>(`/memory/facts?${params.toString()}`);
  },

  createFact(
    factText: string,
    category = 'personal',
    userId = 'default_user',
    confidence = 0.8,
  ): Promise<MemoryFact> {
    return requestJson<MemoryFact>('/memory/facts', {
      method: 'POST',
      body: JSON.stringify({
        user_id: userId,
        fact_text: factText,
        category,
        confidence,
      }),
    });
  },

  deleteFact(factId: number): Promise<DeleteFactResponse> {
    return requestJson<DeleteFactResponse>(`/memory/facts/${factId}`, {
      method: 'DELETE',
    });
  },

  wipeFacts(userId = 'default_user'): Promise<WipeFactsResponse> {
    const params = new URLSearchParams({ user_id: userId });
    return requestJson<WipeFactsResponse>(`/memory/facts?${params.toString()}`, {
      method: 'DELETE',
    });
  },

  listPastCalls(userId = 'default_user', limit = 50): Promise<PastSession[]> {
    const params = new URLSearchParams({
      user_id: userId,
      limit: String(limit),
    });
    return requestJson<PastSession[]>(`/sessions/history?${params.toString()}`);
  },

  clearPastCalls(userId = 'default_user'): Promise<ClearHistoryResponse> {
    const params = new URLSearchParams({ user_id: userId });
    return requestJson<ClearHistoryResponse>(`/sessions/history?${params.toString()}`, {
      method: 'DELETE',
    });
  },
};

export function getExperimentsSettings(): Promise<ExperimentsSettings> {
  return requestApiJson<ExperimentsSettings>('/settings/experiments');
}

export function saveExperimentsSettings(
  settings: Partial<ExperimentsSettings>,
): Promise<ExperimentsSettings> {
  return requestApiJson<ExperimentsSettings>('/settings/experiments', {
    method: 'PUT',
    body: JSON.stringify(settings),
  });
}

export async function fetchLlmModels(baseUrl: string, apiKey?: string): Promise<string[]> {
  const payload: { base_url: string; api_key?: string } = { base_url: baseUrl };
  if (apiKey !== undefined) {
    payload.api_key = apiKey;
  }
  const data = await requestApiJson<{ models: string[] }>('/llm/models', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return data.models;
}

export function testLlmConnection(
  baseUrl: string,
  apiKey?: string,
  model?: string,
): Promise<LlmTestResponse> {
  const payload: { base_url: string; api_key?: string; model?: string } = {
    base_url: baseUrl,
  };
  if (apiKey !== undefined) {
    payload.api_key = apiKey;
  }
  if (model !== undefined) {
    payload.model = model;
  }
  return requestApiJson<LlmTestResponse>('/llm/test', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function getPersonaPrompts(personaId: string): Promise<PromptBundle> {
  return requestApiJson<PromptBundle>(`/prompts/${encodeURIComponent(personaId)}`);
}

export function saveNsfwPromptOverride(
  personaId: string,
  prompt: string,
): Promise<PromptBundle> {
  return requestApiJson<PromptBundle>(`/prompts/${encodeURIComponent(personaId)}/nsfw`, {
    method: 'PUT',
    body: JSON.stringify({ prompt }),
  });
}

export function resetNsfwPromptOverride(personaId: string): Promise<PromptBundle> {
  return requestApiJson<PromptBundle>(`/prompts/${encodeURIComponent(personaId)}/nsfw`, {
    method: 'DELETE',
  });
}

export async function setSttEngine(engine: SttEngine): Promise<SttEngineResponse> {
  return requestApiJson<SttEngineResponse>('/experiments/stt', {
    method: 'PUT',
    body: JSON.stringify({ engine }),
  });
}
