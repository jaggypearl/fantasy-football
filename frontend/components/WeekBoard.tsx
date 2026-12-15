"use client";

import { useEffect, useState } from "react";
import Bobblehead from "@/components/Bobblehead";
import { POSITIONS, getBoard, type BoardRow, type Player, type Position } from "@/lib/api";
import { ordinal, signed } from "@/lib/insights";
import { forgetRecent, readRecent } from "@/lib/recent";
import { getTeam } from "@/lib/teams";
import { useRequest } from "@/lib/useRequest";

interface Props {
  week: number | null; // null until /weeks answers; the board waits so it matches the week picker
  onSelect: (player: Player) => void;
}

type Filter = Position | "ALL";

// Shown before a player is picked: the week at a glance, built from the model's own outputs.
export default function WeekBoard({ week, onSelect }: Props) {
  const [filter, setFilter] = useState<Filter>("ALL");
  const position = filter === "ALL" ? null : filter;
  const board = useRequest(week === null ? null : `board:${week}:${filter}`, (signal) =>
    getBoard(week ?? undefined, position, signal),
  );
  const data = board.state.status === "success" ? board.state.data : null;

  return (
    <section className="board" aria-label={week ? `Week ${week} board` : "Week board"}>
      <RecentlyViewed onSelect={onSelect} />

      <div className="board-head">
        <h2 className="section-label">{week ? `Week ${week} board` : "Week board"}</h2>
        <div className="segmented segmented-sm" role="group" aria-label="Board position">
          {(["ALL", ...POSITIONS] as Filter[]).map((f) => (
            <button
              key={f}
              type="button"
              className="segmented-item"
              aria-pressed={f === filter}
              onClick={() => setFilter(f)}
            >
              {f === "ALL" ? "All" : f}
            </button>
          ))}
        </div>
      </div>

      {board.state.status === "error" ? (
        <p className="empty-note">The board couldn&apos;t load. Search for a player above.</p>
      ) : (
        <>
          {filter === "ALL" && <Leaders rows={data?.leaders ?? null} onSelect={onSelect} />}

          <div className="board-grid">
            <Panel
              title="Above their usual"
              blurb="Projected furthest above their season average, for their position."
              rows={data?.above_average ?? null}
              onSelect={onSelect}
              value={(r) => signed(r.gap ?? 0)}
              detail={averageDetail}
            />
            <Panel
              title="Below their usual"
              blurb="Projected furthest under their season average. Often a role or matchup change."
              rows={data?.below_average ?? null}
              onSelect={onSelect}
              value={(r) => signed(r.gap ?? 0)}
              detail={averageDetail}
            />
            <Panel
              title="Highest ceilings"
              blurb="The top of each player's range: one in ten similar projections ended higher."
              rows={data?.ceilings ?? null}
              onSelect={onSelect}
              value={(r) => (r.range ? r.range.ceiling.toFixed(1) : "–")}
              detail={(r) => `${r.projected_ppr.toFixed(1)} proj`}
            />
            <Panel
              title="Soft matchups"
              blurb="Strong projections against defenses allowing the most PPR to the position."
              rows={data?.soft_matchups ?? null}
              onSelect={onSelect}
              value={(r) => r.projected_ppr.toFixed(1)}
              detail={(r) => (r.matchup ? `${r.opponent} ${ordinal(r.matchup.rank)} vs ${r.player.position}` : "")}
            />
          </div>
        </>
      )}
    </section>
  );
}

// The season average with its sample size: a big gap over three games means less than one over twelve.
function averageDetail(r: BoardRow): string {
  return `${r.projected_ppr.toFixed(1)} proj · ${r.season_average?.toFixed(1)} avg, ${r.season_games} g`;
}

function Leaders({ rows, onSelect }: { rows: BoardRow[] | null; onSelect: (p: Player) => void }) {
  return (
    <ol className="leaders-grid" aria-label="Top projection at each position">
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
                  <span className="pos-tag">{row.player.position}</span>
                  <span className="leader-name">{row.player.player_name}</span>
                  <span className="leader-meta">
                    {row.player.team} vs {row.opponent}
                    {row.range && ` · ${row.range.floor.toFixed(0)}–${row.range.ceiling.toFixed(0)}`}
                  </span>
                </span>
                <span className="leader-ppr tabular">{row.projected_ppr.toFixed(1)}</span>
              </button>
            </li>
          ))}
    </ol>
  );
}

interface PanelProps {
  title: string;
  blurb: string;
  rows: BoardRow[] | null;
  onSelect: (player: Player) => void;
  value: (row: BoardRow) => string;
  detail: (row: BoardRow) => string;
}

function Panel({ title, blurb, rows, onSelect, value, detail }: PanelProps) {
  return (
    <div className="board-panel">
      <h3 className="board-title">{title}</h3>
      <p className="board-blurb">{blurb}</p>
      <ol className="board-list">
        {rows === null
          ? [0, 1, 2, 3, 4].map((i) => (
              <li key={i} className="board-row" aria-hidden="true">
                <span className="skeleton skeleton-label" />
              </li>
            ))
          : rows.length === 0
            ? <li className="board-empty">Nobody fits this week.</li>
            : rows.map((row) => (
                <li key={row.player.player_id}>
                  <button type="button" className="board-row" onClick={() => onSelect(row.player)}>
                    <Bobblehead team={getTeam(row.player.team)} size={24} still />
                    <span className="board-who">
                      <span className="board-name">{row.player.player_name}</span>
                      <span className="board-meta">
                        {row.player.position} · {row.player.team} vs {row.opponent}
                      </span>
                    </span>
                    <span className="board-numbers">
                      <span className="board-value tabular">{value(row)}</span>
                      <span className="board-detail tabular">{detail(row)}</span>
                    </span>
                  </button>
                </li>
              ))}
      </ol>
    </div>
  );
}

function RecentlyViewed({ onSelect }: { onSelect: (player: Player) => void }) {
  // Read after mount: localStorage doesn't exist during the server render.
  const [recent, setRecent] = useState<Player[]>([]);
  useEffect(() => setRecent(readRecent()), []);
  if (recent.length === 0) return null;

  return (
    <div className="recent">
      <h2 className="section-label">Recently viewed</h2>
      <ul className="picked">
        {recent.map((p) => (
          <li key={p.player_id}>
            <button type="button" className="chip" onClick={() => onSelect(p)}>
              {p.player_name}
              <span className="chip-meta">
                {p.position} · {p.team}
              </span>
            </button>
          </li>
        ))}
        <li>
          <button
            type="button"
            className="chip chip-quiet"
            onClick={() => {
              forgetRecent();
              setRecent([]);
            }}
          >
            Clear
          </button>
        </li>
      </ul>
    </div>
  );
}
