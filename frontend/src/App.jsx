import React, { useEffect, useRef, useState } from "react";
import LiquidPageSweep from "./components/LiquidPageSweep.jsx";
import Navbar from "./components/Navbar.jsx";
import SiteFooter from "./components/SiteFooter.jsx";
import BenchmarksPage from "./pages/BenchmarksPage.jsx";
import HistoryPage from "./pages/HistoryPage.jsx";
import ScreeningPage from "./pages/ScreeningPage.jsx";

function getNavOrder(tab, stage) {
  if (tab === "benchmarks") return 2;
  if (tab === "history") return 3;
  return stage === "stage2_biopsy" ? 1 : 0;
}

function getNavTint(tab, stage) {
  if (tab === "benchmarks") return "#0ea5e9";
  if (tab === "history") return "#3b82f6";
  return stage === "stage2_biopsy" ? "#6366f1" : "#14b8a6";
}

export default function App() {
  const [activeTab, setActiveTab] = useState("screening");
  const [activeStage, setActiveStage] = useState("stage1_clinical");
  const [theme, setTheme] = useState(() => {
    if (typeof window === "undefined") return "light";
    try {
      return localStorage.getItem("oraloncoai-theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  const isDark = theme === "dark";

  useEffect(() => {
    document.documentElement.classList.toggle("dark", isDark);
    try {
      localStorage.setItem("oraloncoai-theme", theme);
    } catch {}
  }, [theme, isDark]);

  const toggleTheme = () => setTheme((prev) => (prev === "dark" ? "light" : "dark"));

  const pendingNavRef = useRef(null);
  const [targetNav, setTargetNav] = useState(null);
  const [liquidSweep, setLiquidSweep] = useState({
    key: 0,
    direction: 1,
    tintHex: "#14b8a6",
  });

  const [patientForm, setPatientForm] = useState({
    patient_id: "",
    patient_name: "",
    age: 54,
    gender: "Male",
    tobacco_use: 1,
    betel_quid: 1,
    smoking: 0,
    alcohol: 0,
    lesion_duration_months: 4.0,
  });

  const navigateWithLiquid = (nextTab, nextStage = activeStage) => {
    const currentTarget = pendingNavRef.current;
    if (
      (!currentTarget && nextTab === activeTab && nextStage === activeStage) ||
      (currentTarget && nextTab === currentTarget.tab && nextStage === currentTarget.stage)
    ) {
      return;
    }

    const refTab = currentTarget?.tab ?? activeTab;
    const refStage = currentTarget?.stage ?? activeStage;
    const direction = getNavOrder(nextTab, nextStage) >= getNavOrder(refTab, refStage) ? 1 : -1;
    const tintHex = getNavTint(nextTab, nextStage);

    pendingNavRef.current = { tab: nextTab, stage: nextStage };
    setTargetNav({ tab: nextTab, stage: nextStage });
    setLiquidSweep((prev) => ({
      key: prev.key + 1,
      direction,
      tintHex,
    }));
  };

  const handleLiquidSwap = () => {
    const pending = pendingNavRef.current;
    if (!pending) return;
    pendingNavRef.current = null;
    setActiveTab(pending.tab);
    setActiveStage(pending.stage);
    setTargetNav(null);
  };

  const navTab = targetNav?.tab ?? activeTab;
  const navStage = targetNav?.stage ?? activeStage;

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-page)] text-[var(--text-primary)]">
      <Navbar
        activeTab={navTab}
        onTabChange={(nextTab) => navigateWithLiquid(nextTab, navStage)}
        activeStage={navStage}
        onStageChange={(nextStage) => navigateWithLiquid("screening", nextStage)}
        navResetKey={liquidSweep.key}
        isDark={isDark}
        onToggleTheme={toggleTheme}
      />
      <LiquidPageSweep
        sweepKey={liquidSweep.key}
        direction={liquidSweep.direction}
        pointerY={0.5}
        tintHex={liquidSweep.tintHex}
        isDark={isDark}
        duration={0.48}
        onSwap={handleLiquidSwap}
      />
      <main className="mx-auto w-full max-w-[1440px] flex-1 px-2.5 pb-8 pt-1 sm:px-4 sm:pb-12 lg:px-5">
        {activeTab === "screening" && (
          <ScreeningPage
            activeStage={activeStage}
            onStageChange={(nextStage) => navigateWithLiquid("screening", nextStage)}
            patientForm={patientForm}
            onPatientFormChange={setPatientForm}
            isDark={isDark}
          />
        )}
        {activeTab === "benchmarks" && <BenchmarksPage isDark={isDark} />}
        {activeTab === "history" && (
          <HistoryPage
            isDark={isDark}
            onRegistryChange={(regInfo) =>
              setPatientForm((prev) => ({
                ...prev,
                patient_id: regInfo?.next_suggested_id || "",
              }))
            }
          />
        )}
      </main>
      <SiteFooter isDark={isDark} />
    </div>
  );
}
