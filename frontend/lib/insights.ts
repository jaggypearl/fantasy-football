import type { Matchup } from "./api";

export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${n}${suffix}`;
}

// A matchup in words. Rank 1 is the defense that has allowed the most PPR per game to the position.
// The thirds are a reading aid, not a model input: the model sees the opponent through its own features.
export function matchupTone(m: Matchup): "Favorable" | "Neutral" | "Tough" {
  const third = m.of / 3;
  return m.rank <= third ? "Favorable" : m.rank > m.of - third ? "Tough" : "Neutral";
}

export function matchupSentence(m: Matchup): string {
  return `${m.opponent} allows the ${ordinal(m.rank)}-most PPR to ${m.position}s (${m.ppr_allowed_per_game.toFixed(1)} per game)`;
}

// Tiers in the spirit of Boris Chen's: players whose projections sit close together share a tier, and a new
// tier starts at a gap noticeably wider than the typical one. Expects values sorted high to low.
export function tierBreaks(values: number[], maxTiers = 6): number[] {
  if (values.length < 3) return values.map(() => 1);
  const gaps = values.slice(1).map((v, i) => values[i] - v);
  const typical = gaps.reduce((a, b) => a + b, 0) / gaps.length;
  const threshold = Math.max(1, typical * 2);
  // Take the widest qualifying gaps first, so a cap on tiers keeps the most meaningful breaks.
  const breaks = gaps
    .map((gap, i) => ({ gap, i }))
    .filter(({ gap }) => gap >= threshold)
    .sort((a, b) => b.gap - a.gap)
    .slice(0, maxTiers - 1)
    .map(({ i }) => i);
  const tiers: number[] = [];
  let tier = 1;
  values.forEach((_, i) => {
    tiers.push(tier);
    if (breaks.includes(i)) tier++;
  });
  return tiers;
}

export function signed(value: number, digits = 1): string {
  return `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(digits)}`;
}

export function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}
