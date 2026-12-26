import GlassSurface from './GlassSurface';

const ACCENT_PALETTE = {
  teal: {
    light: { tint: '#0d9488', badgeBg: 'rgba(13, 148, 136, 0.14)', badgeBorder: 'rgba(13, 148, 136, 0.32)', badgeInk: '#0f766e' },
    dark:  { tint: '#18181b', badgeBg: 'rgba(45, 212, 191, 0.16)', badgeBorder: 'rgba(45, 212, 191, 0.42)', badgeInk: '#5eead4' }
  },
  indigo: {
    light: { tint: '#4f46e5', badgeBg: 'rgba(79, 70, 229, 0.13)', badgeBorder: 'rgba(79, 70, 229, 0.32)', badgeInk: '#4338ca' },
    dark:  { tint: '#18181b', badgeBg: 'rgba(129, 140, 248, 0.18)', badgeBorder: 'rgba(165, 180, 252, 0.44)', badgeInk: '#c7d2fe' }
  },
  sky: {
    light: { tint: '#0284c7', badgeBg: 'rgba(2, 132, 199, 0.13)', badgeBorder: 'rgba(2, 132, 199, 0.32)', badgeInk: '#0369a1' },
    dark:  { tint: '#18181b', badgeBg: 'rgba(56, 189, 248, 0.18)', badgeBorder: 'rgba(125, 211, 252, 0.42)', badgeInk: '#7dd3fc' }
  },
  blue: {
    light: { tint: '#2563eb', badgeBg: 'rgba(37, 99, 235, 0.13)', badgeBorder: 'rgba(37, 99, 235, 0.32)', badgeInk: '#1d4ed8' },
    dark:  { tint: '#18181b', badgeBg: 'rgba(96, 165, 250, 0.18)', badgeBorder: 'rgba(147, 197, 253, 0.42)', badgeInk: '#93c5fd' }
  }
};

export default function PageGlassBanner({
  badge,
  title,
  subtitle,
  accent = 'teal',
  isDark = false,
  rightSlot = null,
  className = ''
}) {
  const tokens = (ACCENT_PALETTE[accent] || ACCENT_PALETTE.teal)[isDark ? 'dark' : 'light'];

  return (
    <div className={`mb-3.5 sm:mb-5 w-full ${className}`.trim()}>
      <GlassSurface
        width="100%"
        height="auto"
        borderRadius={20}
        refraction={1}
        depth={22}
        zoom={1}
        dispersion={0.28}
        frost={7}
        tint={tokens.tint}
        tintOpacity={isDark ? 0.56 : 0.13}
        saturation={1.12}
        brightness={1}
        shine={1.15}
        lightAngle={12}
        shadow={0.32}
        elasticity={0.45}
        interactive={true}
        followPointer={true}
        adaptive={false}
        intro={false}
        className={`glass-surface--banner glass-surface--banner-${accent}`}
      >
        <div className="w-full flex flex-wrap items-center justify-between gap-2.5 sm:gap-3">
          <div className="min-w-0 flex-1">
            {badge && (
              <span
                className="inline-flex items-center px-3 py-1 rounded-full text-[11px] font-bold tracking-wider uppercase font-num"
                style={{
                  backgroundColor: tokens.badgeBg,
                  border: `1px solid ${tokens.badgeBorder}`,
                  color: tokens.badgeInk
                }}
              >
                {badge}
              </span>
            )}
            <h1 className="font-display text-[21px] sm:text-[26px] lg:text-[30px] font-bold leading-tight mt-2 sm:mt-2.5 text-slate-900 dark:text-white">
              {title}
            </h1>
            {subtitle && (
              <p className="text-[12.5px] sm:text-[13.5px] lg:text-[14px] font-medium leading-snug mt-1 sm:mt-1.5 text-slate-700 dark:text-zinc-300 font-num">
                {subtitle}
              </p>
            )}
          </div>
          {rightSlot && <div className="w-full sm:w-auto shrink-0 flex flex-wrap items-center gap-2">{rightSlot}</div>}
        </div>
      </GlassSurface>
    </div>
  );
}
