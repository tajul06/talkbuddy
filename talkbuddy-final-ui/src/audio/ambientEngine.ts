import type { RoomSoundId } from '../config/personas';

type WebkitWindow = Window & {
  webkitAudioContext?: typeof AudioContext;
};

function getAudioContextConstructor(): typeof AudioContext | undefined {
  if (typeof window === 'undefined') return undefined;
  return window.AudioContext || (window as WebkitWindow).webkitAudioContext;
}

// ============================================================================
// WEB AUDIO API — PROCEDURAL AMBIENT ROOM SOUNDSCAPES
// ============================================================================
export class AmbientRoomEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private activeNodes: AudioNode[] = [];
  private currentMode: RoomSoundId = 'silence';
  private volume = 0.35;

  private stopNodes(): void {
    this.activeNodes.forEach((node) => {
      try {
        const stoppable = node as AudioNode & { stop?: () => void };
        if (stoppable.stop) stoppable.stop();
        if (node.disconnect) node.disconnect();
      } catch {
        // Ignore already-stopped or disconnected nodes during cleanup
      }
    });
    this.activeNodes = [];
  }

  dispose(): void {
    this.stopNodes();
    if (this.ctx) {
      try {
        this.ctx.close();
      } catch {
        // Ignore close errors if context is already closed
      }
      this.ctx = null;
      this.masterGain = null;
    }
  }

  private ensureContext(): boolean {
    if (!this.ctx) {
      const AudioCtx = getAudioContextConstructor();
      if (!AudioCtx) return false;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.setValueAtTime(0.0001, this.ctx.currentTime);
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return true;
  }

  setVolume(vol: number): void {
    this.volume = vol;
    if (this.ctx && this.masterGain && this.currentMode !== 'silence') {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setTargetAtTime(Math.max(0.0001, vol * 0.2), now, 0.12);
    }
  }

  setMode(mode: RoomSoundId): void {
    if (mode === this.currentMode) return;
    this.currentMode = mode;

    if (mode === 'silence') {
      if (this.ctx && this.masterGain) {
        const now = this.ctx.currentTime;
        this.masterGain.gain.cancelScheduledValues(now);
        this.masterGain.gain.setTargetAtTime(0.0001, now, 0.14);
      }
      setTimeout(() => {
        if (this.currentMode === 'silence') this.stopNodes();
      }, 400);
      return;
    }

    if (!this.ensureContext() || !this.ctx || !this.masterGain) return;
    this.stopNodes();

    const ctx = this.ctx;
    const bufferSize = ctx.sampleRate * 3;
    const noiseBuffer = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
    const out = noiseBuffer.getChannelData(0);

    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    let b5 = 0;
    let b6 = 0;
    for (let i = 0; i < bufferSize; i++) {
      const w = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      out[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.04;
      b6 = w * 0.115926;
    }

    if (mode === 'rain') {
      const src = ctx.createBufferSource();
      src.buffer = noiseBuffer;
      src.loop = true;

      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(920, ctx.currentTime);
      bp.Q.setValueAtTime(0.55, ctx.currentTime);

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(2200, ctx.currentTime);

      src.connect(bp);
      bp.connect(lp);
      lp.connect(this.masterGain);
      src.start();
      this.activeNodes.push(src, bp, lp);
    } else if (mode === 'cafe') {
      const src = ctx.createBufferSource();
      src.buffer = noiseBuffer;
      src.loop = true;

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(400, ctx.currentTime);

      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfo.frequency.setValueAtTime(0.2, ctx.currentTime);
      lfoGain.gain.setValueAtTime(95, ctx.currentTime);
      lfo.connect(lfoGain);
      lfoGain.connect(lp.frequency);

      src.connect(lp);
      lp.connect(this.masterGain);
      src.start();
      lfo.start();
      this.activeNodes.push(src, lp, lfo, lfoGain);
    } else if (mode === 'lofi') {
      const src = ctx.createBufferSource();
      src.buffer = noiseBuffer;
      src.loop = true;

      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(620, ctx.currentTime);

      const nGain = ctx.createGain();
      nGain.gain.setValueAtTime(0.4, ctx.currentTime);

      src.connect(lp);
      lp.connect(nGain);
      nGain.connect(this.masterGain);
      src.start();
      this.activeNodes.push(src, lp, nGain);

      [130.81, 164.81, 196.0, 246.94].forEach((f, i) => {
        const osc = ctx.createOscillator();
        const oGain = ctx.createGain();
        const padLp = ctx.createBiquadFilter();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(f + (i % 2 === 0 ? 0.2 : -0.2), ctx.currentTime);
        padLp.type = 'lowpass';
        padLp.frequency.setValueAtTime(320, ctx.currentTime);
        oGain.gain.setValueAtTime(0.075, ctx.currentTime);
        osc.connect(padLp);
        padLp.connect(oGain);
        oGain.connect(this.masterGain!);
        osc.start();
        this.activeNodes.push(osc, padLp, oGain);
      });
    }

    const now = ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setTargetAtTime(Math.max(0.0001, this.volume * 0.2), now, 0.22);
  }
}

// ============================================================================
// WEB AUDIO API — 5-SECOND PERSONA VOICE-CADENCE PREVIEW
// ============================================================================
export function playVoicePreview(freqs: number[], onEnd: () => void): () => void {
  try {
    const AudioCtx = getAudioContextConstructor();
    if (!AudioCtx) {
      const t = setTimeout(onEnd, 5000);
      return () => clearTimeout(t);
    }

    const ctx = new AudioCtx();
    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, ctx.currentTime);
    master.gain.exponentialRampToValueAtTime(0.1, ctx.currentTime + 0.16);
    master.gain.setValueAtTime(0.1, ctx.currentTime + 4.4);
    master.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 4.95);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(760, ctx.currentTime);

    master.connect(filter);
    filter.connect(ctx.destination);

    const oscs: OscillatorNode[] = [];
    [0.0, 2.3].forEach((offset) => {
      freqs.forEach((freq, idx) => {
        const start = ctx.currentTime + offset + idx * 0.34;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        osc.type = 'sine';
        osc.frequency.setValueAtTime(freq, start);
        osc.frequency.exponentialRampToValueAtTime(freq * 0.985, start + 0.62);

        gain.gain.setValueAtTime(0.0001, start);
        gain.gain.exponentialRampToValueAtTime(0.22 / (idx * 0.25 + 1), start + 0.08);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.7);

        osc.connect(gain);
        gain.connect(master);
        osc.start(start);
        osc.stop(start + 0.75);
        oscs.push(osc);
      });
    });

    const timeout = setTimeout(() => {
      try {
        ctx.close();
      } catch {
        // Ignore close errors
      }
      onEnd();
    }, 5000);

    return () => {
      clearTimeout(timeout);
      oscs.forEach((o) => {
        try {
          o.stop();
        } catch {
          // Ignore already-stopped oscillators
        }
      });
      try {
        ctx.close();
      } catch {
        // Ignore close errors
      }
    };
  } catch {
    const t = setTimeout(onEnd, 5000);
    return () => clearTimeout(t);
  }
}
