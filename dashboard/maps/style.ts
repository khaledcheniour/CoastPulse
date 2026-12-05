import type { SegmentProps } from "../client";

// Risk ramp: green -> yellow -> red -> dark crimson (ColorBrewer RdYlGn, reversed).
// Each class has its own hue, so neighbouring classes are easy to tell apart on the
// grey basemap; a dark casing under every line (RiskMap) keeps the light middle
// classes visible.
export const RISK_RAMP = ["#1a9850", "#a6d96a", "#ffd92f", "#f46d43", "#a50026"];
export const RISK_LABELS = ["Very Low", "Low", "Moderate", "High", "Very High"];
// Width grows with class too, so risk is never encoded by colour alone.
export const RISK_WIDTH = [2.5, 3, 3.75, 4.75, 6];
export const CASING_COLOR = "#1b1b1b";
export const SELECTED_COLOR = "#00b4ff";

// Current speed ramp: one blue hue, light -> dark (validated --ordinal, light surface),
// kept apart from the warm risk ramp so arrows never read as risk.
export const CURRENT_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"];

export type ColorBy = "risk" | "priority" | "current" | "drift";

export const COLOR_BY_LABEL: Record<ColorBy, string> = {
  risk: "Accumulation risk (quintiles)",
  priority: "Intervention priority",
  current: "Onshore current, Copernicus (m/s)",
  drift: "Onshore surface drift, current + wind (m/s)",
};

export const PROP_OF: Record<Exclude<ColorBy, "risk">, "p" | "u" | "d"> = {
  priority: "p",
  current: "u",
  drift: "d",
};

export function speedClass(speed: number, breaks: number[]): number {
  let k = 0;
  while (k < breaks.length && speed > breaks[k]) k++;
  return k;
}

/** Quintile breaks of a numeric property (4 inner breaks). */
export function quintileBreaks(values: number[]): number[] {
  const v = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return [];
  return [0.2, 0.4, 0.6, 0.8].map((q) => v[Math.min(v.length - 1, Math.floor(q * v.length))]);
}

export function classOf(p: SegmentProps, by: ColorBy, breaks: number[]): number | null {
  if (by === "risk") return p.c;
  const v = p[PROP_OF[by]];
  if (v === null || v === undefined || !Number.isFinite(v)) return null;
  let k = 0;
  while (k < breaks.length && v > breaks[k]) k++;
  return k;
}
