'use client';

import { useEffect, useRef, useState } from 'react';
import './LiquidDrag.css';

const VERTEX = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = vec2(p.x, 1.0 - p.y);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT_BANNER = `#version 300 es
precision highp float;
in vec2 uv;
out vec4 fragColor;

uniform sampler2D cardA, cardB;
uniform vec3 bgA, bgB;
uniform vec3 effects;
uniform float aspect, progress, velocity, pointerY, glowStrength;

float bell(float x) { return exp(-x * x); }

vec3 layer(sampler2D tex, vec2 p, float split, vec3 base) {
  vec2 dx = dFdx(p), dy = dFdy(p);
  vec4 c = textureGrad(tex, p, dx, dy);
  if (split < 0.00005) return c.rgb + base * (1.0 - c.a);
  vec4 r = textureGrad(tex, p - vec2(split, 0.0), dx, dy);
  vec4 b = textureGrad(tex, p + vec2(split, 0.0), dx, dy);
  return vec3(r.r, c.g, b.b) + base * (1.0 - vec3(r.a, c.a, b.a));
}

vec3 slideBanner(vec2 p, float offset, vec3 bg, sampler2D card, float split) {
  vec2 light = (p - vec2(0.24 - offset * 0.14, 0.35)) * vec2(min(aspect * 0.18, 1.8), 1.0);
  vec3 color = bg + glowStrength * exp(-2.8 * dot(light, light));
  vec2 q = vec2(p.x + offset * 0.075, p.y);
  return layer(card, q, split, color);
}

void main() {
  float amount = smoothstep(0.0, 0.18, min(progress, 1.0 - progress));
  float speed = clamp(velocity, -3.0, 3.0);
  float y = uv.y - pointerY;
  float bow = bell(y * 3.45);
  float curl = cos(uv.y * 6.28318 - 0.45) * 0.017;
  float edge = 1.125 - 1.25 * progress + amount * (curl + 0.035 * speed - 0.185 * tanh(speed * 0.62) * bow);
  float d = uv.x - edge;
  float w = 1.0 + 0.08 * sin(uv.y * 5.4 - progress * 4.0) - 0.16 * bow;
  float x = d / w;
  float lens = bell(x * (14.0 + 2.0 * bow));
  float band = bell(x * 6.2);

  vec2 p = uv;
  p.x += (x * 0.92 * lens - 0.004 * sin(x * 48.0) * band + 0.011 * speed * band) * amount * effects.x;
  p.y += (y * 0.020 * lens + 0.011 * sin(uv.y * 7.5 + x * 21.0) * band) * amount * effects.x;

  float split = (0.005 * lens + 0.0016 * band) * effects.y * amount;
  float mixEdge = smoothstep(-0.014, 0.014, d);

  vec3 color;
  if (mixEdge < 1.0) color = slideBanner(p, progress, bgA, cardA, split);
  if (mixEdge > 0.0) {
    vec3 other = slideBanner(p, progress - 1.0, bgB, cardB, split);
    color = mixEdge == 1.0 ? other : mix(color, other, mixEdge);
  }

  float ridge = x + 0.023 * cos(uv.y * 6.28318) + 0.008 + 0.008 * sin(uv.y * 14.0);
  float glint = smoothstep(-1.25, 1.25, speed);
  float gleam = 0.19 * bell(ridge * 63.0) + 0.095 * bell(ridge * 34.0);
  gleam += mix(0.23, 0.035, glint) * bell((ridge + 0.083) * 90.0);
  gleam += mix(0.052, 0.223, glint) * bell((ridge - 0.134) * 92.0);
  gleam += 0.075 * bell((ridge - 0.207) * 52.0) + 0.061 * bell((ridge + 0.174) * 44.0);

  color += amount * effects.z * (gleam * (1.0 - color * 0.58) + 0.12 * band * (0.55 - color));
  fragColor = vec4(color, 1.0);
}`;

const clamp = (n, min, max) => Math.min(max, Math.max(min, n));

function makeProgram(gl, fragSource) {
  const program = gl.createProgram();
  for (const [type, source] of [
    [gl.VERTEX_SHADER, VERTEX],
    [gl.FRAGMENT_SHADER, fragSource]
  ]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }
  gl.useProgram(program);
  return program;
}

function roundRectPath(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function wrapText(ctx, text, maxWidth, maxLines = 2) {
  const words = String(text || '').split(/\s+/);
  const lines = [];
  let line = '';
  for (const word of words) {
    const test = line ? `${line} ${word}` : word;
    if (ctx.measureText(test).width > maxWidth && line) {
      lines.push(line);
      line = word;
      if (lines.length === maxLines - 1) break;
    } else {
      line = test;
    }
  }
  const consumed = lines.join(' ').split(/\s+/).filter(Boolean).length;
  const rest = words.slice(consumed).join(' ');
  if (rest) {
    let finalLine = rest;
    while (ctx.measureText(finalLine).width > maxWidth && finalLine.length > 4) {
      finalLine = `${finalLine.slice(0, -2).trim()}…`;
    }
    lines.push(finalLine);
  }
  return lines;
}

function createBannerRenderer(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false });
  if (!gl) return null;
  const program = makeProgram(gl, FRAGMENT_BANNER);
  if (!program) return null;

  const uniforms = {};
  for (const key of ['aspect', 'progress', 'velocity', 'pointerY', 'bgA', 'bgB', 'effects', 'glowStrength']) {
    uniforms[key] = gl.getUniformLocation(program, key);
  }
  gl.uniform1i(gl.getUniformLocation(program, 'cardA'), 0);
  gl.uniform1i(gl.getUniformLocation(program, 'cardB'), 1);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);

  const buffer = document.createElement('canvas');
  const ctx = buffer.getContext('2d');
  const swatch = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
  swatch.canvas.width = swatch.canvas.height = 1;

  const cache = new Map();
  let lastSig = '';
  let cachedItems = [];

  function parseBg(value) {
    swatch.clearRect(0, 0, 1, 1);
    swatch.fillStyle = value || '#f0fdfa';
    swatch.fillRect(0, 0, 1, 1);
    return Array.from(swatch.getImageData(0, 0, 1, 1).data.slice(0, 3), v => v / 255);
  }

  function upload(texture) {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, buffer);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.generateMipmap(gl.TEXTURE_2D);
  }

  function paintCard(item, entry, w, h, logicalH, isDark, displayFont, uiFont) {
    const s = h / Math.max(1, logicalH);
    buffer.width = w;
    buffer.height = h;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);

    entry.bg = parseBg(item.background);

    const padX = Math.round((w / s < 640 ? 18 : 26) * s);
    const maxTextW = Math.max(120 * s, w - padX * 2);

    // Vertically centered block: Badge pill + Title (with harmonized Inter numeral) + Subtitle
    const badgeH = 22 * s;
    const titleSizePx = Math.round((w / s < 640 ? 21 : 27) * s);
    const subSizePx = Math.round((w / s < 640 ? 12 : 13.5) * s);
    const lineGap1 = 10 * s;
    const lineGap2 = 7 * s;

    ctx.font = `500 ${subSizePx}px ${uiFont}`;
    const subLines = item.subtitle ? wrapText(ctx, item.subtitle, maxTextW, w / s < 720 ? 2 : 1) : [];
    const subH = subLines.length * (subSizePx * 1.38);

    const blockH = badgeH + lineGap1 + titleSizePx * 1.08 + (subH ? lineGap2 + subH : 0);
    let y = (h - blockH) / 2;

    // 1. Pill Badge
    if (item.badge) {
      const badgeFontPx = Math.round(11 * s);
      ctx.font = `700 ${badgeFontPx}px ${uiFont}`;
      if ('letterSpacing' in ctx) ctx.letterSpacing = `${0.6 * s}px`;
      const bText = item.badge.toUpperCase();
      const bTextW = ctx.measureText(bText).width;
      const bPadX = 11 * s;
      const pillW = Math.min(maxTextW, bTextW + bPadX * 2);

      ctx.fillStyle = item.badgeBg || (isDark ? `${item.accent}30` : `${item.accent}1f`);
      roundRectPath(ctx, padX, y, pillW, badgeH, badgeH / 2);
      ctx.fill();

      ctx.strokeStyle = isDark ? `${item.accent}55` : `${item.accent}40`;
      ctx.lineWidth = Math.max(1, 1 * s);
      ctx.stroke();

      ctx.fillStyle = item.badgeColor || (isDark ? '#e2e8f0' : item.accent);
      ctx.textBaseline = 'middle';
      ctx.fillText(bText, padX + bPadX, y + badgeH / 2 + 0.5 * s);
      if ('letterSpacing' in ctx) ctx.letterSpacing = '0px';
    }
    y += badgeH + lineGap1;

    // 2. Display Title with harmonized straight Inter digit (matches .font-display .font-num)
    const parts = String(item.title || '').split(/(\d+)/);
    ctx.textBaseline = 'alphabetic';
    let cursorX = padX;
    const baselineY = y + titleSizePx * 0.86;
    ctx.fillStyle = item.color || (isDark ? '#ffffff' : '#0f172a');

    for (const part of parts) {
      if (!part) continue;
      if (/^\d+$/.test(part)) {
        ctx.font = `600 ${Math.round(titleSizePx * 0.84)}px ${uiFont}`;
      } else {
        ctx.font = `700 ${titleSizePx}px ${displayFont}`;
      }
      if (cursorX + ctx.measureText(part).width > padX + maxTextW) {
        ctx.fillText(part, cursorX, baselineY, Math.max(20, padX + maxTextW - cursorX));
        break;
      }
      ctx.fillText(part, cursorX, baselineY);
      cursorX += ctx.measureText(part).width;
    }
    y += titleSizePx * 1.08 + lineGap2;

    // 3. Pipeline Subtitle
    if (subLines.length) {
      ctx.font = `500 ${subSizePx}px ${uiFont}`;
      ctx.fillStyle = item.subtitleColor || (isDark ? '#cbd5e1' : '#334155');
      ctx.textBaseline = 'top';
      subLines.forEach((line, idx) => {
        ctx.fillText(line, padX, y + idx * subSizePx * 1.38);
      });
    }

    upload(entry.card);
    entry.ready = true;
  }

  function ensureEntry(index) {
    let entry = cache.get(index);
    if (!entry) {
      entry = { card: gl.createTexture(), bg: [0.95, 0.98, 0.98], ready: false };
      cache.set(index, entry);
    }
    return entry;
  }

  return {
    reset() {
      lastSig = '';
    },
    draw(items, position, speed, y, options, at) {
      const { distortion, dispersion, shine, isDark, displayFont, uiFont, logicalH } = options;
      const w = canvas.width;
      const h = canvas.height;
      if (!w || !h || !items.length) return false;

      const aspect = w / h;
      const sig = `${Math.round(w / 8)}x${Math.round(h / 8)}|${isDark ? 1 : 0}|${displayFont}|${uiFont}|${JSON.stringify(items)}`;

      if (sig !== lastSig) {
        lastSig = sig;
        cachedItems = items;
        // Clean obsolete indices if item count shrunk
        cache.forEach((entry, idx) => {
          if (idx >= items.length) {
            gl.deleteTexture(entry.card);
            cache.delete(idx);
          }
        });
        items.forEach((item, idx) => {
          paintCard(item, ensureEntry(idx), w, h, logicalH, isDark, displayFont, uiFont);
        });
      }

      const base = Math.floor(position);
      const progress = position - base;
      const current = at(base);
      const next = at(base + 1);
      const a = cache.get(current);
      const b = progress > 0.0001 ? cache.get(next) : a;
      if (!a?.ready || !b?.ready || !cachedItems.length) return false;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, a.card);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, b.card);

      gl.uniform3fv(uniforms.bgA, a.bg);
      gl.uniform3fv(uniforms.bgB, b.bg);
      gl.uniform3f(uniforms.effects, distortion, dispersion, shine);
      gl.uniform1f(uniforms.aspect, aspect);
      gl.uniform1f(uniforms.progress, progress);
      gl.uniform1f(uniforms.velocity, speed);
      gl.uniform1f(uniforms.pointerY, y);
      gl.uniform1f(uniforms.glowStrength, isDark ? 0.075 : 0.085);

      gl.viewport(0, 0, w, h);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      return true;
    },
    dispose() {
      cache.forEach(entry => gl.deleteTexture(entry.card));
      cache.clear();
      gl.deleteProgram(program);
    }
  };
}

export default function LiquidDrag({
  items = [],
  activeIndex,
  initialIndex = 0,
  draggable = false,
  keyboard = false,
  showArrows = false,
  showHint = false,
  loop = false,
  duration = 0.76,
  dragSensitivity = 1.05,
  distortion = 1,
  dispersion = 1,
  shine = 1,
  maxDpr = 2,
  isDark = false,
  displayFont = '"Cormorant Garamond", Georgia, serif',
  uiFont = '"Inter", system-ui, sans-serif',
  height = 120,
  onIndexChange,
  onTransitionStart,
  className = '',
  style,
  ariaLabel = 'Active screening pipeline stage'
}) {
  const root = useRef(null);
  const surface = useRef(null);
  const controls = useRef(null);
  const itemsRef = useRef(items);
  itemsRef.current = items;

  const count = items.length;
  const initIdx = clamp(Math.round(typeof activeIndex === 'number' ? activeIndex : initialIndex), 0, Math.max(0, count - 1));
  const [index, setIndex] = useState(initIdx);
  const [fallback, setFallback] = useState(true);

  const options = {
    draggable,
    loop,
    duration,
    dragSensitivity,
    distortion,
    dispersion,
    shine,
    maxDpr,
    isDark,
    displayFont,
    uiFont,
    logicalH: height,
    onIndexChange,
    onTransitionStart
  };
  const latest = useRef(options);
  latest.current = options;

  const itemsSig = JSON.stringify(items);

  useEffect(() => {
    controls.current?.refresh();
  }, [itemsSig, isDark, distortion, dispersion, shine, displayFont, uiFont, maxDpr, height]);

  // Controlled external sync (e.g., clicking navbar Stage 1 / Stage 2 pills)
  useEffect(() => {
    if (typeof activeIndex !== 'number' || count < 2) return;
    controls.current?.goTo(activeIndex, true);
  }, [activeIndex, count]);

  useEffect(() => {
    if (!count) return undefined;
    const host = root.current;
    const canvas = surface.current;
    if (!host || !canvas) return undefined;

    const motion = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    const at = n => (latest.current.loop ? ((n % count) + count) % count : clamp(n, 0, count - 1));

    let frame = 0;
    let last = 0;
    let selected = clamp(Math.round(typeof activeIndex === 'number' ? activeIndex : initialIndex), 0, count - 1);
    let position = selected;
    let target = selected;
    let velocity = 0;
    let pointerY = 0.5;
    let drag = null;
    let tween = null;

    function refresh() {
      if (!frame) frame = requestAnimationFrame(tick);
    }

    let renderer = createBannerRenderer(canvas);
    setIndex(selected);

    function tick(now) {
      frame = 0;
      const dt = clamp((now - last) / 1000, 0.001, 0.05);
      last = now;
      const opts = latest.current;
      const before = position;

      if (drag && renderer && !motion?.matches) {
        const offset = position - target;
        const decay = Math.exp(-20 * dt);
        const travel = (velocity + 20 * offset) * dt;
        position = target + (offset + travel) * decay;
        velocity = (velocity - 20 * travel) * decay;
        if (Math.abs(target - position) < 0.0001 && Math.abs(velocity) < 0.001) {
          position = target;
          velocity = 0;
        }
      } else if (tween) {
        const t = !renderer || motion?.matches || tween.length <= 0 ? 1 : clamp((now - tween.start) / tween.length, 0, 1);
        let ease = t * t * (3 - 2 * t);
        if (tween.momentum !== null) {
          const slope = 1 - tween.momentum;
          ease = (1 - (1 + 7 * t * slope) * Math.exp(-7 * t)) / (1 - (1 + 7 * slope) * Math.exp(-7));
        }
        position = tween.from + (tween.to - tween.from) * ease;
        velocity += ((position - before) / dt - velocity) * (1 - Math.exp(-dt / 0.035));
        if (t === 1) {
          selected = position = target = at(tween.to);
          tween = null;
          velocity = 0;
        }
      }

      const width = host.clientWidth;
      const h = host.clientHeight;
      if (width && h && renderer) {
        const dpr = Math.min(window.devicePixelRatio || 1, Math.max(0.5, opts.maxDpr), Math.sqrt(2600000 / (width * h)));
        const w = Math.round(width * dpr);
        const ch = Math.round(h * dpr);
        if (canvas.width !== w || canvas.height !== ch) {
          canvas.width = w;
          canvas.height = ch;
        }
        const ready = renderer.draw(itemsRef.current, position, velocity, pointerY, opts, at);
        if (!tween && !drag) setFallback(!ready);
      } else if (!renderer) {
        setFallback(true);
      }

      if (tween || (drag && renderer && !motion?.matches && (position !== target || Math.abs(velocity) > 0.001))) {
        refresh();
      }
    }

    function animateTo(to, release, fromExternal = false) {
      const opts = latest.current;
      const lead = target - position;
      target = opts.loop ? to : at(to);
      const next = at(target);
      const distance = Math.min(1, Math.abs(target - position));
      const length = Math.max(0, opts.duration) * (release ? 800 : 1000 * Math.sqrt(distance));

      tween = {
        from: position,
        to: target,
        start: performance.now(),
        length: position === target ? 0 : length,
        momentum: release && distance > 0 ? clamp((1.38 * lead) / (target - position), 0, 1) : null
      };

      if (next !== selected) {
        const dir = next > selected ? 1 : -1;
        opts.onTransitionStart?.({ nextIndex: next, direction: dir, pointerY });
        selected = next;
        setIndex(next);
        if (!fromExternal) opts.onIndexChange?.(next, pointerY);
      }
      refresh();
    }

    function go(step) {
      if (count < 2 || drag) return;
      pointerY = 0.5;
      const next = (tween?.to ?? selected) + step;
      if (Math.abs(next - position) > 2 || (!latest.current.loop && at(next) !== next)) return;
      animateTo(next, false, false);
    }

    function goTo(targetIdx, fromExternal = false) {
      if (count < 2) return;
      const safe = at(targetIdx);
      if (safe === selected && !tween && !drag) return;
      if (tween?.to === safe) return;
      pointerY = 0.5;
      animateTo(safe, false, fromExternal);
    }

    function down(e) {
      if (!e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0) || !latest.current.draggable || count < 2 || e.target.closest('button')) {
        return;
      }
      const bounds = host.getBoundingClientRect();
      try {
        host.setPointerCapture(e.pointerId);
      } catch {}
      host.style.cursor = 'grabbing';
      host.focus({ preventScroll: true });
      drag = { id: e.pointerId, x: e.clientX, origin: position, time: e.timeStamp, speed: 0, bounds };
      tween = null;
      velocity = 0;
      target = position;
      pointerY = clamp((e.clientY - bounds.top) / bounds.height, 0, 1);
    }

    function move(e) {
      if (!drag || drag.id !== e.pointerId) return;
      const { bounds, origin, x } = drag;
      const delta = ((x - e.clientX) * latest.current.dragSensitivity) / bounds.width;
      const value = clamp(origin + delta, Math.ceil(origin) - 1, Math.floor(origin) + 1);
      const next = latest.current.loop ? value : at(value);
      const speed = ((next - target) * 1000) / Math.max(8, e.timeStamp - drag.time);
      drag.speed = 0.4 * drag.speed + 0.6 * speed;
      drag.time = e.timeStamp;
      pointerY = clamp((e.clientY - bounds.top) / bounds.height, 0, 1);
      target = next;
      refresh();
    }

    function up(e) {
      if (!drag || drag.id !== e.pointerId) return;
      const { origin, speed, time } = drag;
      const delta = target - origin;
      const flick = e.timeStamp - time < 100 && Math.abs(speed) > 0.55 && Math.abs(delta) > 0.025;
      const advance = e.type === 'pointerup' && (Math.abs(delta) > 0.14 || flick);
      const to = advance ? (delta > 0 ? Math.floor(origin) + 1 : Math.ceil(origin) - 1) : Math.round(origin);
      drag = null;
      host.style.cursor = latest.current.draggable ? 'grab' : '';
      animateTo(to, true, false);
    }

    function lost(event) {
      event.preventDefault();
      renderer?.dispose();
      renderer = null;
      setFallback(true);
    }

    function restored() {
      renderer = createBannerRenderer(canvas);
      refresh();
    }

    function fontsReady() {
      renderer?.reset();
      refresh();
    }

    controls.current = { go, goTo, refresh };
    const observer = new ResizeObserver(refresh);
    observer.observe(host);
    document.fonts?.addEventListener('loadingdone', fontsReady);
    document.fonts?.ready?.then(fontsReady).catch(() => {});
    host.addEventListener('pointerdown', down);
    host.addEventListener('pointermove', move);
    host.addEventListener('pointerup', up);
    host.addEventListener('pointercancel', up);
    host.addEventListener('lostpointercapture', up);
    canvas.addEventListener('webglcontextlost', lost);
    canvas.addEventListener('webglcontextrestored', restored);
    refresh();

    return () => {
      controls.current = null;
      observer.disconnect();
      document.fonts?.removeEventListener('loadingdone', fontsReady);
      host.removeEventListener('pointerdown', down);
      host.removeEventListener('pointermove', move);
      host.removeEventListener('pointerup', up);
      host.removeEventListener('pointercancel', up);
      host.removeEventListener('lostpointercapture', up);
      canvas.removeEventListener('webglcontextlost', lost);
      canvas.removeEventListener('webglcontextrestored', restored);
      cancelAnimationFrame(frame);
      renderer?.dispose();
    };
  }, [count]);

  if (!count) return null;
  const item = items[index] ?? items[0];
  const canDrag = draggable && count > 1;

  return (
    <div
      ref={root}
      className={`liquid-drag liquid-drag--banner ${className}`.trim()}
      data-theme={isDark ? 'dark' : 'light'}
      role="region"
      aria-label={ariaLabel}
      tabIndex={keyboard && count > 1 ? 0 : undefined}
      onKeyDown={e => {
        if (!keyboard || count < 2 || e.altKey || e.ctrlKey || e.metaKey || e.repeat) return;
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
          e.preventDefault();
          controls.current?.go(e.key === 'ArrowRight' ? 1 : -1);
        }
      }}
      style={{
        height,
        borderColor: item.borderColor || (isDark ? `${item.accent}55` : `${item.accent}40`),
        touchAction: canDrag ? 'pan-y pinch-zoom' : 'auto',
        cursor: canDrag ? 'grab' : 'default',
        background: item.background || (isDark ? '#0f172a' : '#f0fdfa'),
        ...style
      }}
    >
      <canvas
        ref={surface}
        aria-hidden="true"
        className="liquid-drag__canvas"
        style={{ visibility: fallback ? 'hidden' : 'visible' }}
      />

      {fallback && (
        <div className="liquid-drag__banner-fallback px-5 sm:px-6" aria-hidden="true">
          <span
            className="inline-block w-fit rounded-full px-2.5 py-0.5 text-[11px] font-bold uppercase tracking-wider"
            style={{
              backgroundColor: item.badgeBg || `${item.accent}22`,
              color: item.badgeColor || item.accent
            }}
          >
            {item.badge}
          </span>
          <div className="font-display mt-1.5 text-[22px] font-bold leading-tight sm:text-[26px]" style={{ color: item.color }}>
            {item.title}
          </div>
          {item.subtitle && (
            <p className="mt-1 truncate text-[12.5px] font-medium sm:text-[13.5px]" style={{ color: item.subtitleColor }}>
              {item.subtitle}
            </p>
          )}
        </div>
      )}

      {showArrows && count > 1 && (
        <>
          <button
            type="button"
            className="liquid-drag__arrow liquid-drag__prev"
            aria-label="Switch to Stage 1: Clinical Mouth Photo Screening"
            title="Switch to Stage 1: Clinical"
            disabled={!loop && index === 0}
            onClick={() => controls.current?.go(-1)}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ transform: 'rotate(180deg)' }}>
              <path d="M5 12h14m-6-6 6 6-6 6" />
            </svg>
          </button>
          <button
            type="button"
            className="liquid-drag__arrow liquid-drag__next"
            aria-label="Switch to Stage 2: Histopathology Biopsy Confirmation"
            title="Switch to Stage 2: Biopsy"
            disabled={!loop && index === count - 1}
            onClick={() => controls.current?.go(1)}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M5 12h14m-6-6 6 6-6 6" />
            </svg>
          </button>
        </>
      )}

      {showHint && count > 1 && (
        <span className="liquid-drag__hint" aria-hidden="true">
          {index === 0 ? 'Drag left → Biopsy' : '← Drag right · Clinical'}
        </span>
      )}

      <span className="liquid-drag__status" aria-live="polite" aria-atomic="true">
        {item.title}
      </span>
    </div>
  );
}
