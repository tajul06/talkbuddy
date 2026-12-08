import React, { useEffect, useRef } from 'react';
import type { AnalyserRef } from '../audio/voiceSocket';

export type VoiceVisualState =
  | 'idle'
  | 'connecting'
  | 'listening'
  | 'thinking'
  | 'speaking'
  | 'muted'
  | 'disconnected';

export interface AcousticThreadProps {
  voiceState: VoiceVisualState;
  micAnalyserRef: AnalyserRef;
  playbackAnalyserRef: AnalyserRef;
  theme: 'dark' | 'light';
  isDimmed: boolean;
}

function readAnalyserRms(analyser: AnalyserNode, buffer: Uint8Array<ArrayBuffer>): {
  rms: number;
  buffer: Uint8Array<ArrayBuffer>;
} {
  let dataArray = buffer;
  if (dataArray.length !== analyser.frequencyBinCount) {
    dataArray = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
  }
  analyser.getByteTimeDomainData(dataArray);
  let sumSq = 0;
  for (let i = 0; i < dataArray.length; i++) {
    const norm = (dataArray[i] - 128) / 128;
    sumSq += norm * norm;
  }
  return {
    rms: dataArray.length > 0 ? Math.sqrt(sumSq / dataArray.length) : 0,
    buffer: dataArray,
  };
}

/**
 * Single 1.5px horizontal acoustic thread visualizer driven by live mic/playback analysers.
 */
export function AcousticThread({
  voiceState,
  micAnalyserRef,
  playbackAnalyserRef,
  theme,
  isDimmed,
}: AcousticThreadProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef({ voiceState, theme, isDimmed });

  useEffect(() => {
    stateRef.current = { voiceState, theme, isDimmed };
  }, [voiceState, theme, isDimmed]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let width = 360;
    const height = 64;
    let smoothAmp = 0;
    let dataArray = new Uint8Array(new ArrayBuffer(64));

    const resize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      width = Math.max(180, Math.floor(rect.width));
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener('resize', resize);

    const draw = (now: number) => {
      const t = now * 0.001;
      const { voiceState: vs, theme: th, isDimmed: dim } = stateRef.current;
      const dark = th === 'dark';

      ctx.clearRect(0, 0, width, height);

      const midY = height / 2;
      const segments = 140;

      let targetAmp = 0;
      if (vs === 'listening') {
        const micAnalyser = micAnalyserRef.current;
        if (micAnalyser) {
          const sampled = readAnalyserRms(micAnalyser, dataArray);
          dataArray = sampled.buffer;
          targetAmp = Math.min(18, Math.max(1.2, sampled.rms * 88));
        } else {
          targetAmp = 1.2 + Math.abs(Math.sin(t * 2.1)) * 1.2;
        }
      } else if (vs === 'speaking') {
        const playbackAnalyser = playbackAnalyserRef.current;
        if (playbackAnalyser) {
          const sampled = readAnalyserRms(playbackAnalyser, dataArray);
          dataArray = sampled.buffer;
          targetAmp =
            sampled.rms > 0.004
              ? Math.min(18, Math.max(2.0, sampled.rms * 95))
              : 2.4 + Math.abs(Math.sin(t * 2.6)) * 2.0;
        } else {
          targetAmp =
            6.4 +
            Math.abs(Math.sin(t * 2.6)) * 7.2 +
            Math.abs(Math.sin(t * 4.2 + 1.0)) * 3.4;
        }
      }

      smoothAmp += (targetAmp - smoothAmp) * 0.14;

      const hairlineColor = dim
        ? 'rgba(138, 132, 123, 0.3)'
        : dark
          ? '#292623'
          : '#DDD7CB';
      const neutralColor = dim
        ? 'rgba(237, 234, 228, 0.4)'
        : dark
          ? '#EDEAE4'
          : '#1C1A18';
      const accentColor = dim
        ? 'rgba(200, 100, 75, 0.5)'
        : dark
          ? '#C8644B'
          : '#B8533B';
      const thinkColor = dim
        ? 'rgba(201, 143, 73, 0.45)'
        : dark
          ? '#C98F49'
          : '#B37B35';

      ctx.lineWidth = 1.5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      if (vs === 'idle' || vs === 'muted' || vs === 'disconnected') {
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(width, midY);
        ctx.strokeStyle = hairlineColor;
        ctx.stroke();
      } else if (vs === 'thinking' || vs === 'connecting') {
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(width, midY);
        ctx.strokeStyle = hairlineColor;
        ctx.stroke();

        const segW = width * 0.24;
        const pos = ((t * 0.32) % 1.24) * width - segW * 0.5;
        const x1 = Math.max(0, pos);
        const x2 = Math.min(width, pos + segW);
        if (x2 > x1) {
          ctx.beginPath();
          ctx.moveTo(x1, midY);
          ctx.lineTo(x2, midY);
          ctx.strokeStyle = thinkColor;
          ctx.stroke();
        }
      } else {
        ctx.beginPath();
        for (let i = 0; i <= segments; i++) {
          const u = i / segments;
          const x = u * width;
          const envelope = Math.sin(Math.PI * u) ** 2;

          let yOffset = 0;
          if (vs === 'listening') {
            yOffset =
              (Math.sin(u * Math.PI * 6 + t * 4.8) * 0.65 +
                Math.sin(u * Math.PI * 11 - t * 7.0) * 0.35) *
              smoothAmp *
              envelope;
          } else {
            yOffset =
              (Math.sin(u * Math.PI * 4 - t * 3.5) * 0.6 +
                Math.sin(u * Math.PI * 7 + t * 2.4) * 0.28 +
                Math.sin(u * Math.PI * 2 - t * 1.7) * 0.12) *
              smoothAmp *
              envelope;
          }

          const y = midY + yOffset;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }

        ctx.strokeStyle = vs === 'speaking' ? accentColor : neutralColor;
        ctx.stroke();
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
    };
  }, [micAnalyserRef, playbackAnalyserRef]);

  return (
    <div ref={containerRef} className="w-full max-w-sm">
      <canvas ref={canvasRef} className="block w-full h-[64px]" />
    </div>
  );
}
