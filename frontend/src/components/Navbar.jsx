import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Camera,
  ClipboardList,
  Menu,
  Microscope,
  Moon,
  Sun,
  X,
} from "lucide-react";
import projectLogo from "../assets/LOGO.png";
import GlassSurface, { GlassLens } from "./GlassSurface.jsx";
import MetallicPaint from "./MetallicPaint.jsx";
import SlideCommit from "./SlideCommit.jsx";

export default function Navbar({
  activeTab,
  onTabChange,
  activeStage,
  onStageChange,
  navResetKey = 0,
  isDark = false,
  onToggleTheme,
}) {
  const [isDesktopNav, setIsDesktopNav] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia("(min-width: 1280px)").matches : true
  );
  const [isPhoneNav, setIsPhoneNav] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia("(max-width: 639px)").matches : false
  );
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [navHidden, setNavHidden] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const headerRef = useRef(null);
  const lastScrollYRef = useRef(0);
  const scrollAccumRef = useRef(0);
  const navHiddenRef = useRef(false);
  const modalOpenRef = useRef(false);
  const hiddenBeforeModalRef = useRef(false);
  navHiddenRef.current = navHidden;
  modalOpenRef.current = modalOpen;

  useEffect(() => {
    setNavHidden(false);
    scrollAccumRef.current = 0;
    lastScrollYRef.current = Math.max(0, window.scrollY || document.documentElement.scrollTop || 0);
  }, [activeTab, activeStage, navResetKey]);

  useEffect(() => {
    if (mobileMenuOpen) {
      setNavHidden(false);
      scrollAccumRef.current = 0;
    }
  }, [mobileMenuOpen]);

  useEffect(() => {
    const onModalChange = (e) => {
      const isOpen = Boolean(e?.detail?.open);
      setModalOpen(isOpen);
      if (isOpen) {
        hiddenBeforeModalRef.current = navHiddenRef.current;
      } else {
        const currentY = Math.max(0, window.scrollY || document.documentElement.scrollTop || 0);
        lastScrollYRef.current = currentY;
        scrollAccumRef.current = 0;
        setNavHidden(currentY > 96 ? hiddenBeforeModalRef.current : false);
      }
    };
    window.addEventListener("oralonco-report-modal", onModalChange);
    return () => window.removeEventListener("oralonco-report-modal", onModalChange);
  }, []);

  useEffect(() => {
    let ticking = false;

    const updateNavbarVisibility = () => {
      ticking = false;
      if (mobileMenuOpen) {
        setNavHidden(false);
        return;
      }
      if (modalOpenRef.current) return;

      const currentY = Math.max(0, window.scrollY || document.documentElement.scrollTop || 0);
      const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);

      // Always show near the very top of the page
      if (currentY <= 48) {
        scrollAccumRef.current = 0;
        lastScrollYRef.current = currentY;
        setNavHidden(false);
        return;
      }

      // Ignore bottom overscroll bounce so the bar doesn't flash back at the end
      if (maxScroll > 0 && currentY >= maxScroll - 4) {
        lastScrollYRef.current = currentY;
        return;
      }

      const delta = currentY - lastScrollYRef.current;
      lastScrollYRef.current = currentY;
      if (Math.abs(delta) < 1) return;

      // Reset accumulated distance whenever scroll direction reverses
      if ((delta > 0 && scrollAccumRef.current < 0) || (delta < 0 && scrollAccumRef.current > 0)) {
        scrollAccumRef.current = 0;
      }
      scrollAccumRef.current += delta;

      // Scroll down past header height -> hide navbar
      if (scrollAccumRef.current > 14 && currentY > 96) {
        setNavHidden(true);
        scrollAccumRef.current = 0;
      }
      // Scroll up even slightly -> bring navbar right back
      else if (scrollAccumRef.current < -8) {
        setNavHidden(false);
        scrollAccumRef.current = 0;
      }
    };

    const onScroll = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(updateNavbarVisibility);
    };

    lastScrollYRef.current = Math.max(0, window.scrollY || 0);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [mobileMenuOpen]);

  useEffect(() => {
    const mqDesk = window.matchMedia("(min-width: 1280px)");
    const mqPhone = window.matchMedia("(max-width: 639px)");
    const sync = () => {
      setIsDesktopNav(mqDesk.matches);
      setIsPhoneNav(mqPhone.matches);
      if (mqDesk.matches) setMobileMenuOpen(false);
    };
    sync();
    mqDesk.addEventListener("change", sync);
    mqPhone.addEventListener("change", sync);
    return () => {
      mqDesk.removeEventListener("change", sync);
      mqPhone.removeEventListener("change", sync);
    };
  }, []);

  useEffect(() => {
    if (!mobileMenuOpen) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") setMobileMenuOpen(false);
    };
    const onClickOutside = (e) => {
      if (headerRef.current && !headerRef.current.contains(e.target)) {
        setMobileMenuOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onClickOutside);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onClickOutside);
    };
  }, [mobileMenuOpen]);

  const stageIdx = activeStage === "stage2_biopsy" ? 1 : 0;
  const pageIdx = activeTab === "benchmarks" ? 1 : activeTab === "history" ? 2 : 0;

  const lensTint = "rgba(255, 255, 255, 0.15)";
  const restInk = "#f4f4f5";

  const stageTabs = [
    {
      id: "stage1_clinical",
      label: "Stage 1: Clinical",
      title: "Stage 1: Clinical Mouth Photo Screening",
      Icon: Camera,
      activeColor: "#5eead4",
    },
    {
      id: "stage2_biopsy",
      label: "Stage 2: Biopsy",
      title: "Stage 2: Histopathology Biopsy Confirmation",
      Icon: Microscope,
      activeColor: "#a5b4fc",
    },
  ];

  const pageTabs = [
    {
      id: "screening",
      label: "AI Diagnosis",
      Icon: Activity,
      activeColor: "#38bdf8",
    },
    {
      id: "benchmarks",
      label: "Research Benchmarks",
      Icon: BarChart3,
      activeColor: "#38bdf8",
    },
    {
      id: "history",
      label: "Patient Records",
      Icon: ClipboardList,
      activeColor: "#38bdf8",
    },
  ];

  const renderStageButtons = (isLensFace) => (
    <nav className="glass-nav-track" aria-label={isLensFace ? undefined : "Screening stage"}>
      {stageTabs.map(({ id, label, title, Icon, activeColor }) => (
        <button
          key={id}
          type="button"
          title={isLensFace ? undefined : title}
          tabIndex={isLensFace ? -1 : 0}
          className="glass-nav-btn"
          style={{ color: isLensFace ? activeColor : restInk }}
          onClick={isLensFace ? undefined : () => onStageChange(id)}
        >
          <Icon
            className="h-[17px] w-[17px] shrink-0"
            strokeWidth={isLensFace ? 2.0 : 1.9}
          />
          <span>{label}</span>
        </button>
      ))}
    </nav>
  );

  const renderPageButtons = (isLensFace) => (
    <nav className="glass-nav-track" aria-label={isLensFace ? undefined : "Main navigation"}>
      {pageTabs.map(({ id, label, Icon, activeColor }) => (
        <button
          key={id}
          type="button"
          tabIndex={isLensFace ? -1 : 0}
          className="glass-nav-btn"
          style={{ color: isLensFace ? activeColor : restInk }}
          onClick={isLensFace ? undefined : () => onTabChange(id)}
        >
          <Icon
            className="h-[17px] w-[17px] shrink-0"
            strokeWidth={isLensFace ? 2.0 : 1.9}
          />
          <span>{label}</span>
        </button>
      ))}
    </nav>
  );

  const renderThemeSlider = (width = 132, height = 44, radius = 12) => (
    <SlideCommit
      className="theme-slide-commit"
      label={isDark ? "Light" : "Dark"}
      doneLabel={isDark ? "Dark" : "Light"}
      onConfirm={onToggleTheme}
      trackColor={isDark ? "#141416" : "#0d0d0f"}
      handleColor="#f4f4f5"
      successColor={isDark ? "#f59e0b" : "#1a1a1b"}
      dangerColor="#e5484d"
      width={width}
      height={height}
      radius={radius}
      speed={55}
      returnBounce={0.36}
      landingDip={0.025}
      holdMs={900}
      icon={
        isDark ? (
          <Sun className="h-4 w-4" strokeWidth={2.2} />
        ) : (
          <Moon className="h-4 w-4" strokeWidth={2.2} />
        )
      }
    />
  );

  return (
    <header
      ref={headerRef}
      data-hidden={(navHidden || modalOpen) && !mobileMenuOpen ? "true" : "false"}
      className="site-header-sticky no-print sticky top-2 z-40 mb-3 w-full px-2.5 sm:top-3 sm:mb-5 sm:px-4 lg:px-5 print:hidden"
      style={{ color: "#f4f4f5" }}
    >
      <div className="relative mx-auto max-w-[1440px]">
        <div className="glass-nav-shell">
          <div className="flex w-full min-w-0 flex-nowrap items-center justify-between gap-2 min-[1360px]:gap-3">
            {/* 1. Brand (proportionally larger; zero glow smudge behind logo or title) */}
            <div className="flex shrink-0 items-center gap-1.5 whitespace-nowrap sm:gap-2 min-[1360px]:gap-2.5">
              <div className="flex h-[37px] w-[44px] shrink-0 items-center justify-center sm:h-[45px] sm:w-[54px] xl:h-[50px] xl:w-[60px] min-[1360px]:h-[55px] min-[1360px]:w-[66px]">
                <MetallicPaint
                  angle={70}
                  backgroundColor="transparent"
                  className="metallic-paint--color-glow"
                  color="#ffffff"
                  density={2.0}
                  dispersion={0.2}
                  distortion={0.07}
                  edgeBend={0.68}
                  imageSrc={projectLogo}
                  intro={true}
                  lightMode={false}
                  mouseTilt={0.6}
                  paused={false}
                  preserveColors={true}
                  scale={0.96}
                  softness={0.22}
                  speed={1.0}
                />
              </div>
              <div className="flex h-[33px] w-[124px] shrink-0 items-center sm:h-[40px] sm:w-[148px] xl:h-[42px] xl:w-[158px] min-[1360px]:h-[46px] min-[1360px]:w-[172px]">
                <MetallicPaint
                  angle={70}
                  backgroundColor="transparent"
                  className="metallic-paint--text-glow"
                  color="#ffffff"
                  density={2.4}
                  dispersion={0.16}
                  distortion={0.08}
                  edgeBend={0.75}
                  fontFamily="'Cormorant Garamond', Georgia, serif"
                  fontWeight={700}
                  goldMetal={true}
                  intro={true}
                  lightMode={false}
                  mouseTilt={0.6}
                  paused={false}
                  preserveColors={false}
                  scale={0.94}
                  softness={0.18}
                  speed={1.0}
                  text="OralOncoAI"
                  textTracking={0.035}
                  waveGlow={false}
                />
              </div>
            </div>

            {isDesktopNav ? (
              <>
                {/* 2. Stage Switcher Track (56px tall, 15px radius -> 48px inner buttons, 11px radius) */}
                <GlassSurface
                  adaptive={false}
                  bare
                  borderRadius={15}
                  className="glass-surface--bare-track shrink-0"
                  elasticity={1}
                  height={56}
                  interactive={false}
                  intro={false}
                  width="auto"
                >
                  {renderStageButtons(false)}
                  <GlassLens
                    backingColor="#161618"
                    borderRadius={11}
                    control="tabs"
                    onChange={(idx) => onStageChange(stageTabs[idx].id)}
                    tint={lensTint}
                    value={stageIdx}
                  >
                    {renderStageButtons(true)}
                  </GlassLens>
                </GlassSurface>

                {/* 3. Main Page Tabs Track (56px tall, 15px radius -> 48px inner buttons, 11px radius) */}
                <GlassSurface
                  adaptive={false}
                  bare
                  borderRadius={15}
                  className="glass-surface--bare-track shrink-0"
                  elasticity={1}
                  height={56}
                  interactive={false}
                  intro={false}
                  width="auto"
                >
                  {renderPageButtons(false)}
                  <GlassLens
                    backingColor="#161618"
                    borderRadius={11}
                    control="tabs"
                    onChange={(idx) => onTabChange(pageTabs[idx].id)}
                    tint={lensTint}
                    value={pageIdx}
                  >
                    {renderPageButtons(true)}
                  </GlassLens>
                </GlassSurface>

                {/* 4. Divider + Neutral Black SlideCommit */}
                <div className="flex shrink-0 items-center gap-2.5">
                  <span
                    aria-hidden="true"
                    className="h-7 w-px shrink-0 bg-white/15"
                  />
                  {renderThemeSlider(132, 44, 12)}
                </div>
              </>
            ) : (
              <div className="flex shrink-0 items-center gap-2">
                {!isPhoneNav && <div className="shrink-0">{renderThemeSlider(126, 40, 11)}</div>}
                <button
                  type="button"
                  aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
                  aria-expanded={mobileMenuOpen}
                  aria-controls="mobile-nav-drawer"
                  onClick={() => setMobileMenuOpen((prev) => !prev)}
                  className="flex h-10 w-10 sm:h-11 sm:w-11 shrink-0 cursor-pointer items-center justify-center rounded-[12px] border border-white/20 bg-white/10 text-white transition-colors hover:bg-white/[0.18]"
                >
                  {mobileMenuOpen ? (
                    <X className="h-5 w-5" strokeWidth={2.2} />
                  ) : (
                    <Menu className="h-5 w-5" strokeWidth={2.2} />
                  )}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Mobile / Tablet 3-Line Menu Dropdown */}
        {!isDesktopNav && mobileMenuOpen && (
          <div
            id="mobile-nav-drawer"
            role="menu"
            className="mobile-nav-drawer absolute left-0 right-0 top-[calc(100%+8px)] z-50 flex max-h-[calc(100dvh-84px)] flex-col gap-3 overflow-y-auto rounded-[16px] p-3"
          >
            <div>
              <div className="px-2 pb-1.5 text-[10.5px] font-bold uppercase tracking-wider text-zinc-400">
                Screening Stage
              </div>
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                {stageTabs.map(({ id, title, Icon, activeColor }) => {
                  const isActive = activeTab === "screening" && activeStage === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      role="menuitem"
                      title={title}
                      onClick={() => {
                        setMobileMenuOpen(false);
                        onStageChange(id);
                      }}
                      className={`flex min-h-[44px] w-full cursor-pointer items-center gap-2.5 rounded-[12px] border px-3 text-left text-[13.5px] font-semibold transition-colors ${
                        isActive
                          ? "border-white/20 bg-white/10"
                          : "border-transparent bg-transparent hover:bg-white/[0.06]"
                      }`}
                      style={{ color: isActive ? activeColor : restInk }}
                    >
                      <Icon
                        className="h-[17px] w-[17px] shrink-0"
                        strokeWidth={isActive ? 2.1 : 1.9}
                      />
                      <span className="truncate">{title}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="h-px bg-white/10" />

            <div>
              <div className="px-2 pb-1.5 text-[10.5px] font-bold uppercase tracking-wider text-zinc-400">
                Pages
              </div>
              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
                {pageTabs.map(({ id, label, Icon, activeColor }) => {
                  const isActive = activeTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      role="menuitem"
                      onClick={() => {
                        setMobileMenuOpen(false);
                        onTabChange(id);
                      }}
                      className={`flex min-h-[44px] w-full cursor-pointer items-center gap-2.5 rounded-[12px] border px-3 text-left text-[13.5px] font-semibold transition-colors ${
                        isActive
                          ? "border-white/20 bg-white/10"
                          : "border-transparent bg-transparent hover:bg-white/[0.06]"
                      }`}
                      style={{ color: isActive ? activeColor : restInk }}
                    >
                      <Icon
                        className="h-[17px] w-[17px] shrink-0"
                        strokeWidth={isActive ? 2.1 : 1.9}
                      />
                      <span className="truncate">{label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {isPhoneNav && (
              <>
                <div className="h-px bg-white/10" />
                <div className="flex items-center justify-between gap-3 px-2">
                  <span className="text-[13px] font-semibold text-zinc-200">
                    Appearance
                  </span>
                  {renderThemeSlider(132, 44, 12)}
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </header>
  );
}
