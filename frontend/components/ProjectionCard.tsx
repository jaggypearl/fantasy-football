"use client";

import { useState } from "react";
import Bobblehead from "@/components/Bobblehead";
import type { PlayerProjection, Stats } from "@/lib/api";
import { getTeam, isKnownTeam, type TeamInfo } from "@/lib/teams";

// The team logo, faint behind the card. Decorative only; hidden if the image can't load.
function TeamWatermark({ team }: { team: TeamInfo }) {
  const [failed, setFailed] = useState<string | null>(null);
  if (!team.logo || failed === team.logo) return null;
  return (
    // A plain <img>: it's a decorative remote image, so next/image's optimizer isn't needed.
    <img
      className="card-watermark"
      src={team.logo}
      alt=""
      aria-hidden="true"
      decoding="async"
      onError={() => setFailed(team.logo)}
    />
  );
}

type StatKey = keyof Stats;
type GroupId = "passing" | "rushing" | "receiving";

// The projection laid out like a box score: one line per phase, box-score abbreviations, and the PPR points
// each phase is worth. `weight` is the PPR scoring weight, the same ones the model uses to roll stats up into
// points (passing yd 0.04, pass TD 4, INT -2, rush/rec yd 0.1, rush/rec TD 6, reception 1).
// Keyed by Stats so a renamed API field fails the build here.
const GROUPS: { id: GroupId; label: string; stats: { key: StatKey; abbr: string; label: string; weight: number }[] }[] = [
  {
    id: "passing",
    label: "Passing",
    stats: [
      { key: "passing_attempts", abbr: "ATT", label: "Pass attempts", weight: 0 },
      { key: "passing_yards", abbr: "YDS", label: "Passing yards", weight: 0.04 },
      { key: "passing_tds", abbr: "TD", label: "Passing touchdowns", weight: 4 },
      { key: "interceptions", abbr: "INT", label: "Interceptions", weight: -2 },
    ],
  },
  {
    id: "rushing",
    label: "Rushing",
    stats: [
      { key: "carries", abbr: "CAR", label: "Carries", weight: 0 },
      { key: "rushing_yards", abbr: "YDS", label: "Rushing yards", weight: 0.1 },
      { key: "rushing_tds", abbr: "TD", label: "Rushing touchdowns", weight: 6 },
    ],
  },
  {
    id: "receiving",
    label: "Receiving",
    stats: [
      { key: "receptions", abbr: "REC", label: "Receptions", weight: 1 },
      { key: "receiving_yards", abbr: "YDS", label: "Receiving yards", weight: 0.1 },
      { key: "receiving_tds", abbr: "TD", label: "Receiving touchdowns", weight: 6 },
    ],
  },
];

// TDs and interceptions are small fractions (0.04), so they keep two decimals.
const TWO_DECIMALS = new Set<StatKey>(["passing_tds", "interceptions", "rushing_tds", "receiving_tds"]);

function formatStat(key: StatKey, value: number): string {
  return value.toFixed(TWO_DECIMALS.has(key) ? 2 : 1);
}

const UPDATED = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

function formatUpdated(iso: string): string | null {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? null : UPDATED.format(date);
}

export default function ProjectionCard({ projection }: { projection: PlayerProjection }) {
  const { player, week, opponent, projected_ppr, stats, computed_at } = projection;
  const team = getTeam(player.team);
  const opp = getTeam(opponent);
  const updated = formatUpdated(computed_at);

  // Groups with at least one stat for this position, with the PPR points their stats add up to.
  const groups = GROUPS.map((group) => {
    const rows = group.stats.filter((s) => stats[s.key] !== null);
    const points = rows.reduce((sum, s) => sum + (stats[s.key] as number) * s.weight, 0);
    return { ...group, rows, points };
  }).filter((g) => g.rows.length > 0);

  // The bar shows each phase's share of the positive points; a phase that nets negative gets no segment.
  const barTotal = groups.reduce((sum, g) => sum + Math.max(g.points, 0), 0);

  return (
    <article className="card card-player" aria-label={`${player.player_name} projection`}>
      <TeamWatermark team={team} />
      <div className="card-header">
        <div className="card-sprite">
          <Bobblehead team={team} />
        </div>
        <div className="card-info">
          <p className="card-eyebrow">
            <span className="pos-tag" data-pos={player.position}>
              {player.position}
            </span>
            {isKnownTeam(player.team) ? team.name : player.team}
          </p>
          <h2 className="card-name">{player.player_name}</h2>
          <p className="card-meta">
            Week {week} · vs {isKnownTeam(opponent) ? `${opp.name}` : opponent}
          </p>
        </div>
        <div className="card-ppr">
          <span className="card-ppr-value tabular">{projected_ppr.toFixed(1)}</span>
          <span className="card-ppr-label">Projected PPR</span>
        </div>
      </div>

      {groups.length > 0 && (
        <div className="boxscore">
          {barTotal > 0 && groups.length > 1 && (
            <div className="points-bar" role="img" aria-label="Share of projected points by phase">
              {groups.map((g) =>
                g.points > 0 ? (
                  <span
                    key={g.id}
                    className="points-bar-seg"
                    data-group={g.id}
                    style={{ flexGrow: g.points / barTotal }}
                    title={`${g.label}: ${g.points.toFixed(1)} pts (${Math.round((g.points / barTotal) * 100)}%)`}
                  />
                ) : null,
              )}
            </div>
          )}

          <table className="boxscore-table">
            <caption className="visually-hidden">Projected stat line</caption>
            <tbody>
              {groups.map((g) => (
                <tr key={g.id}>
                  <th scope="row" className="boxscore-group">
                    <span className="group-key" data-group={g.id} aria-hidden="true" />
                    {g.label}
                  </th>
                  <td className="boxscore-stats">
                    <dl>
                      {g.rows.map((s) => (
                        <div key={s.key} className="boxscore-stat">
                          <dt>
                            <abbr title={s.label}>{s.abbr}</abbr>
                          </dt>
                          <dd className="tabular">{formatStat(s.key, stats[s.key] as number)}</dd>
                        </div>
                      ))}
                    </dl>
                  </td>
                  <td className="boxscore-pts tabular">
                    {g.points.toFixed(1)}
                    <span className="boxscore-pts-unit"> pts</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {updated && <p className="card-footnote">Updated {updated}</p>}
    </article>
  );
}

export function ProjectionCardSkeleton() {
  return (
    <div className="card card-player" aria-busy="true" aria-label="Loading projection">
      <div className="card-header">
        <div className="card-sprite">
          <span className="skeleton skeleton-sprite" />
        </div>
        <div className="card-info">
          <span className="skeleton skeleton-line" />
          <span className="skeleton skeleton-title" />
          <span className="skeleton skeleton-line" />
        </div>
        <span className="skeleton skeleton-number" />
      </div>
      <div className="boxscore">
        <span className="skeleton skeleton-bar" />
        {[0, 1].map((i) => (
          <div key={i} className="skeleton-boxrow">
            <span className="skeleton skeleton-label" />
            <span className="skeleton skeleton-value" />
          </div>
        ))}
      </div>
    </div>
  );
}
