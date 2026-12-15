"use client";

import Bobblehead from "@/components/Bobblehead";
import { POSITIONS, getRankings, type Player, type RankedProjection } from "@/lib/api";
import { getTeam } from "@/lib/teams";
import { useRequest } from "@/lib/useRequest";

interface Props {
  week: number | null; // null until /weeks answers; the leaders wait for it so they match the week picker
  onSelect: (player: Player) => void;
}

// Shown before a player is picked: the top projection at each position, one click from the full card.
export default function WeekLeaders({ week, onSelect }: Props) {
  const leaders = useRequest(week === null ? null : `leaders:${week}`, async (signal) => {
    const lists = await Promise.all(POSITIONS.map((p) => getRankings(p, week ?? undefined, 1, signal)));
    return lists.map((l) => l.rankings[0]).filter((r): r is RankedProjection => Boolean(r));
  });

  // Nothing to show is fine here: the search box still works, so a failure stays quiet.
  if (leaders.state.status === "error") return null;
  const rows = leaders.state.status === "success" ? leaders.state.data : null;

  return (
    <section className="leaders" aria-label={week ? `Week ${week} leaders` : "Week leaders"}>
      <h2 className="section-label">{week ? `Week ${week} leaders` : "Week leaders"}</h2>
      <ol className="leaders-grid">
        {rows === null
          ? POSITIONS.map((p) => (
              <li key={p} className="leader" aria-hidden="true">
                <span className="skeleton skeleton-sprite-sm" />
                <span className="skeleton skeleton-line" />
              </li>
            ))
          : rows.map((row, i) => (
              <li key={row.player.player_id}>
                <button type="button" className="leader" onClick={() => onSelect(row.player)}>
                  <Bobblehead team={getTeam(row.player.team)} size={48} delay={i * 0.45} />
                  <span className="leader-text">
                    <span className="pos-tag" data-pos={row.player.position}>
                      {row.player.position}
                    </span>
                    <span className="leader-name">{row.player.player_name}</span>
                    <span className="leader-meta">
                      {row.player.team} vs {row.opponent}
                    </span>
                  </span>
                  <span className="leader-ppr tabular">{row.projected_ppr.toFixed(1)}</span>
                </button>
              </li>
            ))}
      </ol>
    </section>
  );
}
