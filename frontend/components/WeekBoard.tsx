"use client";

import { useEffect, useState } from "react";
import Bobblehead from "@/components/Bobblehead";
import { POSITIONS, getBoard, type LeaderRow, type Player, type Recap, type RecapLine } from "@/lib/api";
import { signed } from "@/lib/insights";
import { forgetRecent, readRecent } from "@/lib/recent";
import { getTeam } from "@/lib/teams";
import { useRequest } from "@/lib/useRequest";

interface Props {
  week: number | null; // null until /weeks answers; the board waits so it matches the week picker
  onSelect: (player: Player) => void;
}

// Shown before a player is picked: this week's leaders, then how last week went.
export default function WeekBoard({ week, onSelect }: Props) {
  const board = useRequest(week === null ? null : `board:${week}`, (signal) => getBoard(week ?? undefined, signal));
  const data = board.state.status === "success" ? board.state.data : null;

  return (
    <section className="board" aria-label="This week and last week">
      <RecentlyViewed onSelect={onSelect} />

      {board.state.status === "error" ? (
        <p className="empty-note">The board couldn&apos;t load. Search for a player above.</p>
      ) : (
        <>
          <div>
            <h2 className="section-label">{week ? `Week ${week} leaders` : "Leaders"}</h2>
            <Leaders rows={data?.leaders ?? null} onSelect={onSelect} />
          </div>
          {data?.recap && <LastWeek recap={data.recap} onSelect={onSelect} />}
          {data === null && <div className="card skeleton-compare" aria-hidden="true" />}
        </>
      )}
    </section>
  );
}

function Leaders({ rows, onSelect }: { rows: LeaderRow[] | null; onSelect: (p: Player) => void }) {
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

function LastWeek({ recap, onSelect }: { recap: Recap; onSelect: (p: Player) => void }) {
  const busts = recap.positions.filter((p) => p.bust);
  return (
    <>
      {busts.length > 0 && (
        <div>
          <h2 className="section-label">Week {recap.week} busts</h2>
          <ol className="leaders-grid" aria-label={`Biggest bust at each position, week ${recap.week}`}>
            {busts.map(({ position, bust }) => (
              <li key={position}>
                <BustTile line={bust as RecapLine} onSelect={onSelect} />
              </li>
            ))}
          </ol>
          <p className="table-note">
            The biggest shortfall against the pre-game projection at each position, among players projected for at
            least 8.
          </p>
        </div>
      )}

      <div>
        <h2 className="section-label">Week {recap.week} top scorers</h2>
        <div className="board-grid">
          {recap.positions.map(({ position, top }) => (
            <div key={position} className="board-panel">
              <h3 className="board-title">{position}</h3>
              <ol className="board-list">
                {top.map((line, i) => (
                  <li key={line.player.player_id}>
                    <button type="button" className="board-row" onClick={() => onSelect(line.player)}>
                      <span className="board-rank tabular">{i + 1}</span>
                      {/* The week's top scorer at each position gets to bobble; the rest wait for a hover. */}
                      <Bobblehead team={getTeam(line.player.team)} size={24} still={i > 0} />
                      <span className="board-who">
                        <span className="board-name">{line.player.player_name}</span>
                        <span className="board-meta">
                          {line.player.team} vs {line.opponent}
                        </span>
                      </span>
                      <span className="board-numbers">
                        <span className="board-value tabular">{line.actual_ppr.toFixed(1)}</span>
                        <span className="board-detail tabular">
                          {line.projected_ppr === null ? "not projected" : `proj ${line.projected_ppr.toFixed(1)}`}
                        </span>
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}

function BustTile({ line, onSelect }: { line: RecapLine; onSelect: (p: Player) => void }) {
  const projected = line.projected_ppr ?? 0;
  return (
    <button type="button" className="leader leader-bust" onClick={() => onSelect(line.player)}>
      <Bobblehead team={getTeam(line.player.team)} size={48} slump />
      <span className="leader-text">
        <span className="pos-tag">{line.player.position}</span>
        <span className="leader-name">{line.player.player_name}</span>
        <span className="leader-meta tabular">
          {line.player.team} vs {line.opponent} · {projected.toFixed(1)} → {line.actual_ppr.toFixed(1)}
        </span>
      </span>
      <span className="leader-ppr tabular">{signed(line.actual_ppr - projected)}</span>
    </button>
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
