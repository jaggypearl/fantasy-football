import Link from "next/link";
import Bobblehead from "@/components/Bobblehead";
import type { SeasonRow } from "@/lib/api";
import { getTeam } from "@/lib/teams";

interface Props {
  rows: SeasonRow[] | null; // null renders a skeleton
  skeletonRows?: number;
}

// Rest-of-season: projected PPR summed over the weeks left, beside what each player has scored so far.
export default function SeasonTable({ rows, skeletonRows = 25 }: Props) {
  const max = Math.max(1, ...(rows ?? []).map((r) => r.projected_ppr));

  return (
    <div className="table-wrap">
      <table className="table" aria-busy={rows === null}>
        <thead>
          <tr>
            <th scope="col" className="col-rank">
              #
            </th>
            <th scope="col">Player</th>
            <th scope="col" className="num col-hide-sm" title="Games left with a projection">
              Gms
            </th>
            <th scope="col" className="num col-hide-sm" title="PPR per game so far this season">
              So far /g
            </th>
            <th scope="col" className="num" title="Projected PPR per game, rest of season">
              Proj /g
            </th>
            <th scope="col" className="col-ppr">
              Rest of season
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
                  <td className="num col-hide-sm" />
                  <td className="num col-hide-sm" />
                  <td className="num" />
                  <td className="col-ppr">
                    <span className="skeleton skeleton-value" />
                  </td>
                </tr>
              ))
            : rows.map((row) => (
                <tr key={row.player.player_id}>
                  <td className="col-rank tabular">{row.rank}</td>
                  <td>
                    <Link className="table-player" href={`/?player_id=${encodeURIComponent(row.player.player_id)}`}>
                      <Bobblehead team={getTeam(row.player.team)} size={24} still />
                      <span className="table-player-text">
                        <span className="table-player-name">{row.player.player_name}</span>
                        <span className="table-player-team">{row.player.team}</span>
                      </span>
                    </Link>
                  </td>
                  <td className="num col-hide-sm tabular">{row.games}</td>
                  <td className="num col-hide-sm tabular muted">
                    {row.season_ppr_per_game === null ? "–" : row.season_ppr_per_game.toFixed(1)}
                  </td>
                  <td className="num tabular">{row.per_game.toFixed(1)}</td>
                  <td className="col-ppr">
                    <span className="ppr-cell">
                      <span className="ppr-bar" aria-hidden="true">
                        <span style={{ width: `${(row.projected_ppr / max) * 100}%` }} />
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
