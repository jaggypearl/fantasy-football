import Link from "next/link";
import { Fragment } from "react";
import Bobblehead from "@/components/Bobblehead";
import RangeBar from "@/components/RangeBar";
import type { RankedProjection } from "@/lib/api";
import { matchupSentence, matchupTone, ordinal, tierBreaks } from "@/lib/insights";
import { getTeam } from "@/lib/teams";

interface Props {
  rows: RankedProjection[] | null; // null renders a skeleton
  skeletonRows?: number;
}

const COLUMNS = 5;

export default function RankingsTable({ rows, skeletonRows = 25 }: Props) {
  // Every range bar shares one scale, so floors and ceilings compare down the list.
  const max = Math.max(1, ...(rows ?? []).map((r) => r.range?.ceiling ?? r.projected_ppr)) * 1.04;
  const tiers = rows ? tierBreaks(rows.map((r) => r.projected_ppr)) : [];

  return (
    <div className="table-wrap">
      <table className="table" aria-busy={rows === null}>
        <thead>
          <tr>
            <th scope="col" className="col-rank">
              #
            </th>
            <th scope="col">Player</th>
            <th scope="col" className="col-opp">
              Matchup
            </th>
            <th scope="col" className="col-range">
              Floor – ceiling
            </th>
            <th scope="col" className="col-ppr">
              Proj.
            </th>
          </tr>
        </thead>
        <tbody>
          {rows === null
            ? Array.from({ length: skeletonRows }, (_, i) => (
                <tr key={i}>
                  <td className="col-rank tabular">{i + 1}</td>
                  <td>
                    <span className="skeleton skeleton-label" />
                  </td>
                  <td className="col-opp">
                    <span className="skeleton skeleton-value" />
                  </td>
                  <td className="col-range">
                    <span className="skeleton skeleton-value" />
                  </td>
                  <td className="col-ppr">
                    <span className="skeleton skeleton-value" />
                  </td>
                </tr>
              ))
            : rows.map((row, i) => (
                <Fragment key={row.player.player_id}>
                  {(i === 0 || tiers[i] !== tiers[i - 1]) && (
                    <tr className="tier-row">
                      <th scope="rowgroup" colSpan={COLUMNS}>
                        Tier {tiers[i]}
                      </th>
                    </tr>
                  )}
                  <tr>
                    <td className="col-rank tabular">{row.rank}</td>
                    <td>
                      <Link
                        className="table-player"
                        href={`/?player_id=${encodeURIComponent(row.player.player_id)}&week=${row.week}`}
                      >
                        <Bobblehead team={getTeam(row.player.team)} size={24} still />
                        <span className="table-player-text">
                          <span className="table-player-name">{row.player.player_name}</span>
                          <span className="table-player-team">{row.player.team}</span>
                        </span>
                      </Link>
                    </td>
                    <td className="col-opp" title={row.matchup ? matchupSentence(row.matchup) : undefined}>
                      vs {row.opponent}
                      {row.matchup && (
                        <span className="matchup-rank" data-tone={matchupTone(row.matchup)}>
                          {ordinal(row.matchup.rank)}
                        </span>
                      )}
                    </td>
                    <td className="col-range">
                      {row.range && (
                        <span className="range-cell">
                          <span className="range-end tabular">{row.range.floor.toFixed(0)}</span>
                          <RangeBar range={row.range} value={row.projected_ppr} max={max} />
                          <span className="range-end tabular">{row.range.ceiling.toFixed(0)}</span>
                        </span>
                      )}
                    </td>
                    <td className="col-ppr">
                      <span className="ppr-value tabular">{row.projected_ppr.toFixed(1)}</span>
                    </td>
                  </tr>
                </Fragment>
              ))}
        </tbody>
      </table>
    </div>
  );
}
