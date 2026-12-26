'use client';

import { useEffect, useRef } from 'react';
import './LiquidPageSweep.css';

const VERTEX = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 fragColor;

uniform float phase;      // 0.0 = sweep in (cover), 1.0 = sweep out (reveal)
uniform float progress;   // 0.0 -> 1.0 within active phase
uniform float direction;
uniform float pointerY;
uniform vec3 tintColor;
uniform vec3 baseColor;
uniform float isDark;

float bell(float x) { return exp(-x * x); }

void main() {
  float p = clamp(progress, 0.0, 1.0);
  float ux = direction >= 0.0 ? uv.x : 1.0 - uv.x;

  float cover = 0.0;
  float amount = 0.0;
  float x = 10.0;
  float speed = 0.0;
  float y = uv.y - pointerY;
  float bow = bell(y * 3.1);
  float curl = cos(uv.y * 6.28318 - 0.45) * 0.015;

  if (phase < 0.5) {
    // Phase 1: sweep IN with continuous momentum (no slowdown at midpoint)
    float ease = mix(p, p * p, 0.30);
    amount = smoothstep(0.0, 0.12, p) * (1.0 - smoothstep(0.88, 1.0, p));
    speed = 1.65 * amount;
    float edge = 1.04 - 1.08 * ease + amount * (curl - 0.095 * bow);
    float d = ux - edge;
    float w = 1.0 + 0.07 * sin(uv.y * 5.4 - ease * 4.0) - 0.14 * bow;
    x = d / w;
    cover = smoothstep(-0.014, 0.014, d);
    if (p >= 0.999) {
      cover = 1.0;
      amount = 0.0;
    }
  } else {
    // Phase 2: sweep OUT immediately at peak speed, easing softly to rest
    float inv = 1.0 - p;
    float ease = 1.0 - inv * inv;
    amount = (1.0 - smoothstep(0.86, 1.0, p)) * smoothstep(0.0, 0.06, p + 0.06);
    speed = 1.85 * amount;
    float edge = 1.04 - 1.08 * ease + amount * (curl - 0.105 * bow);
    float d = ux - edge;
    float w = 1.0 + 0.07 * sin(uv.y * 5.4 - ease * 4.0) - 0.14 * bow;
    x = d / w;
    cover = 1.0 - smoothstep(-0.014, 0.014, d);
    if (p >= 0.999) {
      cover = 0.0;
      amount = 0.0;
    }
  }

  if (cover <= 0.001 && amount <= 0.001) {
    fragColor = vec4(0.0);
    return;
  }

  float t = phase < 0.5 ? p * 0.5 : 0.5 + p * 0.5;
  float silk = 0.5 + 0.5 * sin(ux * 5.5 + uv.y * 3.2 - t * 6.28318);
  vec2 lightPos = vec2(ux - (1.0 - t), uv.y - 0.35);
  float softGlow = exp(-3.4 * dot(lightPos, lightPos));
  float tintMix = mix(0.11, 0.18, isDark) + silk * mix(0.05, 0.08, isDark);
  vec3 curtainRgb = mix(baseColor, tintColor, tintMix);
  curtainRgb += mix(vec3(1.0), tintColor, 0.45) * softGlow * mix(0.18, 0.14, isDark);
  curtainRgb = clamp(curtainRgb, 0.0, 1.0);

  float lens = bell(x * (12.0 + 2.0 * bow));
  float band = bell(x * 5.6);
  float ridge = x + 0.023 * cos(uv.y * 6.28318) + 0.008 + 0.008 * sin(uv.y * 14.0);
  float glint = smoothstep(-1.25, 1.25, speed);
  float gleam = 0.22 * bell(ridge * 52.0) + 0.12 * bell(ridge * 28.0);
  gleam += mix(0.24, 0.04, glint) * bell((ridge + 0.08) * 76.0);
  gleam += mix(0.05, 0.24, glint) * bell((ridge - 0.12) * 78.0);
  gleam += 0.09 * bell((ridge - 0.20) * 44.0) + 0.07 * bell((ridge + 0.17) * 38.0);

  vec3 ridgeHighlight = mix(vec3(1.0), mix(tintColor, vec3(1.0), 0.72), 0.35);
  vec3 fringe = vec3(1.0, 0.36, 0.52) * bell((x - 0.020) * 32.0)
              + vec3(0.32, 0.68, 1.0) * bell((x + 0.020) * 32.0);

  float edgeA = clamp((band * 0.22 + lens * 0.26 + gleam * 0.56) * amount, 0.0, 0.85);
  vec3 edgeRgb = clamp(tintColor * 0.42 + ridgeHighlight * (0.48 + gleam * 0.62) + fringe * 0.30, 0.0, 1.0);

  float curtainA = cover;
  vec3 outRgb = edgeRgb * edgeA + (curtainRgb * curtainA) * (1.0 - edgeA);
  float outA = edgeA + curtainA * (1.0 - edgeA);
  outRgb = min(outRgb + ridgeHighlight * gleam * amount * 0.16 * curtainA, vec3(outA));

  fragColor = vec4(outRgb, outA);
}`;

const hexToVec3 = hex => {
  const clean = String(hex || '#14b8a6').replace('#', '');
  const full = clean.length === 3 ? [...clean].map(c => c + c).join('') : clean.slice(0, 6);
  const n = parseInt(full, 16);
  if (Number.isNaN(n)) return [0.08, 0.72, 0.65];
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

const compile = (gl, type, source) => {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  return shader;
};

export default function LiquidPageSweep({
  sweepKey = 0,
  direction = 1,
  pointerY = 0.5,
  tintHex = '#14b8a6',
  isDark = false,
  duration = 0.48,
  onSwap,
  onComplete,
  className = ''
}) {
  const canvasRef = useRef(null);
  const glStateRef = useRef(null);
  const lastKeyRef = useRef(sweepKey);
  const onSwapRef = useRef(onSwap);
  const onCompleteRef = useRef(onComplete);
  onSwapRef.current = onSwap;
  onCompleteRef.current = onComplete;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: false,
      depth: false
    });
    if (!gl) return undefined;

    const vs = compile(gl, gl.VERTEX_SHADER, VERTEX);
    const fs = compile(gl, gl.FRAGMENT_SHADER, FRAGMENT);
    const program = gl.createProgram();
    if (!vs || !fs || !program) return undefined;
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      return undefined;
    }
    gl.useProgram(program);

    const uniforms = {};
    ['phase', 'progress', 'direction', 'pointerY', 'tintColor', 'baseColor', 'isDark'].forEach(k => {
      uniforms[k] = gl.getUniformLocation(program, k);
    });

    const state = { gl, program, uniforms, raf: 0 };
    glStateRef.current = state;

    return () => {
      cancelAnimationFrame(state.raf);
      gl.deleteProgram(program);
      glStateRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (sweepKey === lastKeyRef.current) return;
    lastKeyRef.current = sweepKey;

    const canvas = canvasRef.current;
    const state = glStateRef.current;
    const reduce = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    if (!canvas || !state || reduce) {
      if (canvas) delete canvas.dataset.sweeping;
      onSwapRef.current?.();
      onCompleteRef.current?.();
      return;
    }

    const { gl, program, uniforms } = state;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    if (!vw || !vh) {
      delete canvas.dataset.sweeping;
      onSwapRef.current?.();
      onCompleteRef.current?.();
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 1.5, Math.sqrt(1800000 / (vw * vh)));
    canvas.width = Math.max(1, Math.round(vw * dpr));
    canvas.height = Math.max(1, Math.round(vh * dpr));
    gl.viewport(0, 0, canvas.width, canvas.height);

    const tint = hexToVec3(tintHex);
    const base = isDark ? [0.035, 0.035, 0.039] : [0.933, 0.957, 0.973];
    const inMs = Math.max(160, duration * 0.48 * 1000);
    const outMs = Math.max(170, duration * 0.52 * 1000);

    let stage = 'in'; // 'in' -> 'waitPaint' -> 'out'
    let stageStart = performance.now();

    const drawFrame = (phaseVal, progressVal) => {
      gl.useProgram(program);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(uniforms.phase, phaseVal);
      gl.uniform1f(uniforms.progress, progressVal);
      gl.uniform1f(uniforms.direction, direction >= 0 ? 1 : -1);
      gl.uniform1f(uniforms.pointerY, pointerY);
      gl.uniform3f(uniforms.tintColor, tint[0], tint[1], tint[2]);
      gl.uniform3f(uniforms.baseColor, base[0], base[1], base[2]);
      gl.uniform1f(uniforms.isDark, isDark ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };

    cancelAnimationFrame(state.raf);

    const step = now => {
      if (stage === 'in') {
        const p = Math.min(1, (now - stageStart) / inMs);
        drawFrame(0.0, p);
        if (p >= 1) {
          onSwapRef.current?.();
          stage = 'waitPaint';
        }
        state.raf = requestAnimationFrame(step);
        return;
      }

      if (stage === 'waitPaint') {
        // Exactly 1 covered frame while React paints the new page underneath
        drawFrame(0.0, 1.0);
        stage = 'out';
        stageStart = 0;
        state.raf = requestAnimationFrame(step);
        return;
      }

      // stage === 'out': reveal begins immediately on the very first frame
      if (stageStart === 0) stageStart = now;
      const p = Math.min(1, Math.max(0.04, (now - stageStart) / outMs));
      drawFrame(1.0, p);

      if (p < 1) {
        state.raf = requestAnimationFrame(step);
      } else {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        delete canvas.dataset.sweeping;
        onCompleteRef.current?.();
      }
    };

    canvas.dataset.sweeping = '';
    state.raf = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(state.raf);
      delete canvas.dataset.sweeping;
    };
  }, [sweepKey, direction, pointerY, tintHex, isDark, duration]);

  return <canvas ref={canvasRef} aria-hidden="true" className={`liquid-page-sweep ${className}`.trim()} />;
}
