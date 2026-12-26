// Every call to the projections API lives here, so a response-shape change only touches this file.

const BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

// The season every projection belongs to (the API serves one season).
export const SEASON = 2026;

export const POSITIONS = ["QB", "RB", "WR", "TE"] as const;
export type Position = (typeof POSITIONS)[number];

export function isPosition(value: string | null | undefined): value is Position {
  return POSITIONS.includes(value as Position);
}

export interface Player {
  player_id: string;
  player_name: string;
  position: Position;
  team: string;
}

// Stats that don't apply to a position come back as null (QBs also get null carries).
export interface Stats {
  passing_attempts: number | null;
  passing_yards: number | null;
  passing_tds: number | null;
  interceptions: number | null;
  rushing_yards: number | null;
  rushing_tds: number | null;
  carries: number | null;
  receptions: number | null;
  receiving_yards: number | null;
  receiving_tds: number | null;
}

// The middle 80% (coverage) of how the model's past projections of this size, at this position, turned out.
export interface Range {
  floor: number;
  ceiling: number;
  coverage: number;
}

// Season-to-date PPR the opponent allows per game to this position; rank 1 = allows the most.
export interface Matchup {
  opponent: string;
  position: Position;
  ppr_allowed_per_game: number;
  rank: number;
  of: number;
  games: number;
}

export interface Projection {
  player: Player;
  week: number;
  opponent: string;
  projected_ppr: number;
  stats: Stats;
  computed_at: string;
  range: Range | null;
  matchup: Matchup | null;
}

export interface HistoryWeek {
  week: number;
  opponent: string | null;
  projected_ppr: number | null; // null for weeks before projections were published
  actual_ppr: number | null;
  status: "played" | "did_not_play" | "upcoming";
}

export interface PlayerProjection extends Projection {
  resolved: { query: string; matched_by: "player_id" | "exact" | "nickname" | "last_name" };
  // Weeks this player has projections for; a missing week is usually a bye.
  available_weeks: number[];
  history: HistoryWeek[];
}

export interface RankedProjection extends Projection {
  rank: number;
}

export interface Rankings {
  position: Position;
  week: number;
  limit: number;
  count: number;
  rankings: RankedProjection[];
}

export interface SeasonRow {
  rank: number;
  player: Player;
  projected_ppr: number; // summed over the remaining weeks
  games: number;
  per_game: number;
  season_games: number;
  season_ppr_per_game: number | null;
}

export interface SeasonRankings {
  position: Position;
  from_week: number;
  to_week: number;
  count: number;
  rankings: SeasonRow[];
}

export interface CompareEntry {
  player: Player;
  projection: Projection | null; // null on a bye, or when he is not expected to play
  unavailable?: string | null; // why he is not expected to play
  chance_to_score_most: number | null;
}

export interface Comparison {
  week: number;
  players: CompareEntry[];
}

interface Summary {
  n: number;
  mae: number | null;
  bias: number | null; // positive: players beat their projections on average
}

export interface TrackRecord {
  weeks: number[];
  overall: Summary & {
    correlation: number | null;
    did_not_play: number;
    baseline: { n: number; model_mae: number | null; baseline_mae: number | null };
    // Same position, same week: how often the higher projection was the higher scorer.
    // Optional, so the page still works against an API that predates it.
    head_to_head?: {
      pairs: number;
      rate: number | null;
      clear_gap: number;
      clear_pairs: number;
      clear_rate: number | null;
      baseline_rate: number | null;
    };
    range: { coverage_target: number; n: number; hit_rate: number | null };
  };
  test_2025: { season: number; mae: number; by_position: Record<Position, number> } | null;
  by_position: (Summary & { position: Position })[];
  by_week: (Summary & {
    week: number;
    baseline_mae: number | null;
    range_hit_rate: number | null;
    days_before_kickoff: number | null;
  })[];
  last_week: { week: number | null; beat: Miss[]; fell_short: Miss[] };
}

export interface LeaderRow {
  player: Player;
  opponent: string;
  projected_ppr: number;
  range: Range | null;
}

export interface RecapLine {
  player: Player;
  opponent: string;
  actual_ppr: number;
  projected_ppr: number | null; // null when no projection was published for that week
}

export interface Recap {
  week: number;
  positions: { position: Position; top: RecapLine[]; bust: RecapLine | null }[];
}

export interface Board {
  week: number;
  leaders: LeaderRow[];
  recap: Recap | null; // the last played week
}

export interface MatchupGame {
  team: string; // the offense
  opponent: string; // the defense
  ppr_allowed_per_game: number;
  rank: number;
  of: number;
  games: number;
  players: { player: Player; opponent: string; projected_ppr: number }[];
}

export interface Matchups {
  week: number;
  positions: { position: Position; league_average: number; matchups: MatchupGame[] }[];
}

export interface Miss {
  player: Player;
  opponent: string;
  projected_ppr: number;
  actual_ppr: number;
  difference: number;
}

export interface Weeks {
  weeks: number[];
  default_week: number | null;
}

// ---------------------------------------------------------------------------
// Errors: the API answers {"error": {code, message, details}}
// ---------------------------------------------------------------------------

export type ErrorKind =
  | "ambiguous" // 409, details.candidates
  | "player_not_found" // 404, details.suggestions (name lookups only)
  | "player_unavailable" // 404, not expected to play that week; the message says why
  | "week_not_found" // 404, a bye week or a week without projections
  | "unavailable" // 503, or the server could not be reached
  | "other";

export class ApiError extends Error {
  readonly status: number; // 0 for network failures
  readonly code: string;
  readonly kind: ErrorKind;
  readonly candidates: Player[];
  readonly suggestions: Player[];
  readonly availableWeeks: number[];

  constructor(status: number, code: string, message: string, details: Record<string, unknown> = {}) {
    super(message);
    this.status = status;
    this.code = code;
    this.kind = errorKind(status, code);
    this.candidates = asArray<Player>(details.candidates);
    this.suggestions = asArray<Player>(details.suggestions);
    this.availableWeeks = asArray<number>(details.available_weeks);
  }
}

function errorKind(status: number, code: string): ErrorKind {
  if (status === 0 || status === 503) return "unavailable";
  if (status === 409) return "ambiguous";
  if (code === "player_not_found") return "player_not_found";
  if (code === "player_unavailable") return "player_unavailable";
  if (code === "week_not_found" || code === "no_projections") return "week_not_found";
  return "other";
}

function asArray<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : [];
}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

type Value = string | number | undefined | null;
type Params = Record<string, Value | Value[]>;

async function get<T>(path: string, params: Params = {}, signal?: AbortSignal): Promise<T> {
  const query = new URLSearchParams();
  for (const [key, raw] of Object.entries(params)) {
    // An array repeats the key (?player_id=a&player_id=b), which is how FastAPI reads list parameters.
    for (const value of Array.isArray(raw) ? raw : [raw]) {
      if (value !== undefined && value !== null && value !== "") query.append(key, String(value));
    }
  }
  const qs = query.toString();
  const url = `${BASE_URL}${path}${qs ? `?${qs}` : ""}`;

  let response: Response;
  try {
    response = await fetch(url, { signal, headers: { Accept: "application/json" } });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError(0, "network_error", "Could not reach the server.");
  }

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const err = body?.error ?? {};
    throw new ApiError(
      response.status,
      typeof err.code === "string" ? err.code : "http_error",
      typeof err.message === "string" ? err.message : `Request failed (${response.status}).`,
      err.details && typeof err.details === "object" ? err.details : {},
    );
  }
  return body as T;
}

// ---------------------------------------------------------------------------
// Endpoints
// ---------------------------------------------------------------------------

export function getWeeks(signal?: AbortSignal): Promise<Weeks> {
  return get<Weeks>("/weeks", {}, signal);
}

export async function searchPlayers(q: string, signal?: AbortSignal): Promise<Player[]> {
  const body = await get<{ count: number; players: Player[] }>("/players", { q }, signal);
  return body.players;
}

// Prefer player_id; a name can answer 409 with candidates. Omitting week uses the API's default.
export function getPlayerProjection(
  who: { playerId: string } | { name: string },
  week?: number,
  signal?: AbortSignal,
): Promise<PlayerProjection> {
  const params = "playerId" in who ? { player_id: who.playerId } : { name: who.name };
  return get<PlayerProjection>("/projections/player", { ...params, week }, signal);
}

export function getRankings(
  position: Position,
  week?: number,
  limit = 25,
  signal?: AbortSignal,
): Promise<Rankings> {
  return get<Rankings>("/projections/rankings", { position, week, limit }, signal);
}

export function getSeasonRankings(position: Position, limit = 25, signal?: AbortSignal): Promise<SeasonRankings> {
  return get<SeasonRankings>("/projections/season", { position, limit }, signal);
}

export function getComparison(playerIds: string[], week?: number, signal?: AbortSignal): Promise<Comparison> {
  return get<Comparison>("/projections/compare", { player_id: playerIds, week }, signal);
}

export function getTrackRecord(signal?: AbortSignal): Promise<TrackRecord> {
  return get<TrackRecord>("/accuracy", {}, signal);
}

export function getBoard(week?: number, signal?: AbortSignal): Promise<Board> {
  return get<Board>("/projections/board", { week }, signal);
}

export function getMatchups(week?: number, signal?: AbortSignal): Promise<Matchups> {
  return get<Matchups>("/matchups", { week }, signal);
}
