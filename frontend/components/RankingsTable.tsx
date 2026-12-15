import Link from "next/link";
import Bobblehead from "@/components/Bobblehead";
import type { RankedProjection } from "@/lib/api";
import { getTeam } from "@/lib/teams";

interface Props {
  rows: RankedProjection[] | null; // null renders a skeleton
  skeletonRows?: number;
}

export default function RankingsTable({ rows, skeletonRows = 25 }: Props) {
  // Bars are scaled to the top projection in the list, so the gaps between tiers are easy to see.
  const max = rows?.reduce((m, r) => Math.max(m, r.projected_ppr), 0) ?? 0;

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
              Opp
            </th>
            <th scope="col" className="col-ppr">
              Proj. PPR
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
                  <td className="col-ppr">
                    <span className="skeleton skeleton-value" />
                  </td>
                </tr>
              ))
            : rows.map((row) => (
                <tr key={row.player.player_id}>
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
                  <td className="col-opp">vs {row.opponent}</td>
                  <td className="col-ppr">
                    <span className="ppr-cell">
                      <span className="ppr-bar" aria-hidden="true">
                        <span style={{ width: `${max ? (row.projected_ppr / max) * 100 : 0}%` }} />
                      </span>
                      <span className="ppr-value tabular">{row.projected_ppr.toFixed(1)}</span>
                    </span>
                  </td>
                </tr>
              ))}
        </tbody>
      </table>
    </div>
  );
}
