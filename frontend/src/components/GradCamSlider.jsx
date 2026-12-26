import React, { useState } from "react";
import { Columns2, SlidersHorizontal } from "lucide-react";

export default function GradCamSlider({ originalB64, gradcamB64, stageLabel, targetLayer }) {
  const [viewMode, setViewMode] = useState("slider");
  const [splitPct, setSplitPct] = useState(55);

  const origSrc = `data:image/png;base64,${originalB64}`;
  const camSrc = `data:image/png;base64,${gradcamB64}`;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
            Grad-CAM++ Visual Saliency Localization
          </h4>
          <p className="font-num text-xs font-medium text-slate-600">
            {targetLayer ? `Targets ${targetLayer} (${stageLabel})` : `Targets final conv stage (${stageLabel})`}
          </p>
        </div>
        <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs font-medium">
          <button
            type="button"
            onClick={() => setViewMode("slider")}
            className={`flex items-center gap-1 rounded-md px-2.5 py-1 transition ${
              viewMode === "slider"
                ? "bg-white text-slate-900 shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Split Slider
          </button>
          <button
            type="button"
            onClick={() => setViewMode("side_by_side")}
            className={`flex items-center gap-1 rounded-md px-2.5 py-1 transition ${
              viewMode === "side_by_side"
                ? "bg-white text-slate-900 shadow-sm"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Columns2 className="h-3.5 w-3.5" />
            Side-by-Side
          </button>
        </div>
      </div>

      {viewMode === "slider" ? (
        <div className="space-y-2">
          <div className="relative mx-auto aspect-square w-full max-w-[300px] overflow-hidden rounded-xl border border-slate-200 bg-zinc-950 shadow-inner">
            <img
              src={origSrc}
              alt="Original specimen"
              className="h-full w-full object-cover"
            />
            <div
              className="absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
            >
              <img
                src={camSrc}
                alt="Grad-CAM++ saliency overlay"
                className="h-full w-full object-cover"
              />
            </div>
            <div
              className="pointer-events-none absolute bottom-0 top-0 w-0.5 bg-white shadow"
              style={{ left: `${splitPct}%` }}
            />
            <span className="pointer-events-none absolute left-2 top-2 rounded bg-black/75 px-2 py-0.5 text-[10px] font-semibold text-white">
              Grad-CAM++
            </span>
            <span className="pointer-events-none absolute right-2 top-2 rounded bg-black/75 px-2 py-0.5 text-[10px] font-semibold text-white">
              Original
            </span>
          </div>
          <div className="mx-auto flex max-w-[300px] items-center gap-2">
            <span className="text-xs font-medium text-slate-600">Original</span>
            <input
              type="range"
              min={0}
              max={100}
              value={splitPct}
              onChange={(e) => setSplitPct(Number(e.target.value))}
              aria-label="Grad-CAM split slider"
              className="h-1.5 flex-1 cursor-pointer appearance-none rounded-lg bg-slate-200 accent-teal-600"
            />
            <span className="text-xs font-medium text-slate-600">Heatmap</span>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
            <img src={origSrc} alt="Original specimen" className="aspect-square max-h-[340px] w-full object-contain" />
            <div className="border-t border-slate-200 px-2.5 py-1.5 text-center text-xs font-semibold text-slate-700">
              Original Specimen
            </div>
          </div>
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
            <img src={camSrc} alt="Grad-CAM++ overlay" className="aspect-square max-h-[340px] w-full object-contain" />
            <div className="border-t border-slate-200 px-2.5 py-1.5 text-center text-xs font-semibold text-teal-800">
              Grad-CAM++ Saliency
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
