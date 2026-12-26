import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function ClinicalAttributionChart({ attribution = [], isDark = false }) {
  const data = attribution.map((item) => {
    const rawDetail = String(item.detail ?? "");
    const displayDetail =
      item.key === "gender" && /^transgender$/i.test(rawDetail.trim())
        ? "Others"
        : item.detail;
    return {
      name: item.label,
      score: Number(item.score || 0),
      maxScore: Number(item.max_score || 0),
      active: Boolean(item.active),
      detail: displayDetail,
    };
  });

  return (
    <div className="h-56 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 4, right: 20, left: 16, bottom: 4 }}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            stroke={isDark ? "#27272a" : "#e2e8f0"}
            horizontal={false}
          />
          <XAxis
            type="number"
            domain={[0, 25]}
            tick={{
              fontSize: 12,
              fontFamily: "Inter, sans-serif",
              fill: isDark ? "#d4d4d8" : "#334155",
              fontWeight: 500,
            }}
            unit=" pt"
          />
          <YAxis
            type="category"
            dataKey="name"
            width={110}
            tick={{
              fontSize: 12,
              fontFamily: "Inter, sans-serif",
              fill: isDark ? "#f4f4f5" : "#1e293b",
              fontWeight: 500,
            }}
          />
          <Tooltip
            formatter={(value, _name, props) => [
              `${value} / ${props.payload.maxScore} pts (${props.payload.detail})`,
              "Risk Contribution",
            ]}
            contentStyle={{
              fontFamily: "Inter, sans-serif",
              borderRadius: "12px",
              backgroundColor: isDark ? "#18181b" : "#ffffff",
              borderColor: isDark ? "#343438" : "#cbd5e1",
              fontSize: "12.5px",
              color: isDark ? "#f4f4f5" : "#0f172a",
            }}
          />
          <Bar dataKey="score" radius={[0, 6, 6, 0]} barSize={16}>
            {data.map((entry, idx) => (
              <Cell
                key={`cell-${idx}`}
                fill={
                  entry.score >= 14
                    ? "#e11d48"
                    : entry.active
                    ? "#f59e0b"
                    : "#94a3b8"
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
