import { TEAMS, type TeamInfo } from "./teams.generated";

export type { TeamInfo };

// The API returns nflverse abbreviations (LA for the Rams, WAS, LV, LAC), which is how TEAMS is keyed.
// These cover the other spellings seen in NFL feeds, so a feed change doesn't silently lose a team.
const ALIASES: Record<string, string> = {
  LAR: "LA",
  STL: "LA",
  WSH: "WAS",
  OAK: "LV",
  SD: "LAC",
  JAC: "JAX",
  ARZ: "ARI",
  BLT: "BAL",
  CLV: "CLE",
  HST: "HOU",
  GNB: "GB",
  KAN: "KC",
  NWE: "NE",
  NOR: "NO",
  SFO: "SF",
  TAM: "TB",
};

// Shown for an abbreviation we can't place: neutral colors, no logo.
export const FALLBACK_TEAM: TeamInfo = {
  abbr: "",
  name: "Unknown team",
  nickname: "",
  primary: "#8A8072",
  secondary: "#D9CDB8",
  logo: null,
};

export function getTeam(abbr: string | null | undefined): TeamInfo {
  const key = (abbr ?? "").trim().toUpperCase();
  const team = TEAMS[ALIASES[key] ?? key];
  return team ?? { ...FALLBACK_TEAM, abbr: key };
}

export function isKnownTeam(abbr: string | null | undefined): boolean {
  const key = (abbr ?? "").trim().toUpperCase();
  return (ALIASES[key] ?? key) in TEAMS;
}
