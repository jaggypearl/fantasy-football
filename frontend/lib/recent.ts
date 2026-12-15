import type { Player } from "./api";

// Players opened on this device, newest first. Kept in localStorage, so it never leaves the browser.
const KEY = "recent-players";
const MAX = 6;

export function readRecent(): Player[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter((p) => p && typeof p.player_id === "string").slice(0, MAX) : [];
  } catch {
    return [];
  }
}

export function rememberPlayer(player: Player): void {
  try {
    const next = [player, ...readRecent().filter((p) => p.player_id !== player.player_id)].slice(0, MAX);
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // Storage can be full or blocked (private windows); the list is a convenience, so skip it.
  }
}

export function forgetRecent(): void {
  try {
    localStorage.removeItem(KEY);
  } catch {
    // Nothing to clear.
  }
}
