"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import Bobblehead from "@/components/Bobblehead";
import PlayerSearch from "@/components/PlayerSearch";
import RangeBar from "@/components/RangeBar";
import StatusMessage, { RequestError } from "@/components/StatusMessage";
import WeekSelect from "@/components/WeekSelect";
import { SEASON, getComparison, getWeeks, type CompareEntry, type Player } from "@/lib/api";
import { matchupSentence, matchupTone, ordinal, percent } from "@/lib/insights";
import { parseWeek } from "@/lib/params";
import { getTeam } from "@/lib/teams";
import { useRequest } from "@/lib/useRequest";

const MAX_PLAYERS = 4;
// Below this chance of scoring the most, the top player is a lean rather than a clear start.
const CLEAR_START = 0.6;

// The URL (?id=...&id=...&week=) is the source of truth, so a comparison can be shared.
export default function CompareView() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const ids = params.getAll("id").slice(0, MAX_PLAYERS);
  const urlWeek = parseWeek(params.get("week"));

  // Names of players picked here, for their chips before the comparison loads.
  const [known, setKnown] = useState<Record<string, Player>>({});

  const weeks = useRequest("weeks", getWeeks);
  const weeksData = weeks.state.status === "success" ? weeks.state.data : null;
  const comparison = useRequest(ids.length >= 2 ? JSON.stringify([ids, urlWeek]) : null, (signal) =>
    getComparison(ids, urlWeek ?? undefined, signal),
  );
  const data = comparison.state.status === "success" ? comparison.state.data : null;
  const week = urlWeek ?? data?.week ?? weeksData?.default_week ?? null;

  function navigate(nextIds: string[], nextWeek: number | null) {
    const query = new URLSearchParams();
    nextIds.forEach((id) => query.append("id", id));
    if (nextWeek !== null) query.set("week", String(nextWeek));
    router.replace(`${pathname}?${query}`, { scroll: false });
  }

  function add(player: Player) {
    setKnown((k) => ({ ...k, [player.player_id]: player }));
    if (!ids.includes(player.player_id) && ids.length < MAX_PLAYERS) navigate([...ids, player.player_id], urlWeek);
  }

  const nameOf = (id: string) =>
    known[id]?.player_name ?? data?.players.find((p) => p.player.player_id === id)?.player.player_name ?? "Player";

  return (
    <>
      <header className="page-header">
        <p className="page-eyebrow">
          {SEASON} season{week ? ` · Week ${week}` : ""}
        </p>
        <h1 className="page-title">Start / sit</h1>
        <p className="page-subtitle">
          Put two to four players side by side and see how often each one comes out on top.
        </p>
      </header>

      <div className="lookup-controls">
        <PlayerSearch
          selectedName={null}
          onSelect={add}
          clearOnSelect
          placeholder={ids.length >= MAX_PLAYERS ? `Up to ${MAX_PLAYERS} players` : "Add a player"}
        />
        <WeekSelect weeks={weeksData?.weeks ?? null} value={week} onChange={(w) => navigate(ids, w)} />
      </div>

      {ids.length > 0 && (
        <ul className="picked" aria-label="Players being compared">
          {ids.map((id) => (
            <li key={id}>
              <button
                type="button"
                className="chip"
                onClick={() => navigate(
                  ids.filter((x) => x !== id),
                  urlWeek,
                )}
                aria-label={`Remove ${nameOf(id)}`}
              >
                {nameOf(id)}
                <span className="chip-meta" aria-hidden="true">
                  ✕
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}

      <section className="result" aria-live="polite">
        {ids.length < 2 && (
          <p className="empty-note">
            {ids.length === 0 ? "Add the players you're deciding between." : "Add at least one more player."}
          </p>
        )}
        {comparison.state.status === "loading" && <div className="card skeleton-compare" aria-busy="true" />}
        {comparison.state.status === "error" && (
          <RequestError error={comparison.state.error} onRetry={comparison.retry} />
        )}
        {data && <Comparison entries={data.players} />}
      </section>
    </>
  );
}

function Comparison({ entries }: { entries: CompareEntry[] }) {
  const playing = entries.filter((e) => e.projection && e.chance_to_score_most !== null);
  if (playing.length < 2) {
    return (
      <StatusMessage
        title="Not enough players have a game this week"
        body="A player with no projection is on a bye or not expected to play. Try another week."
      />
    );
  }

  const ranked = [...playing].sort((a, b) => (b.chance_to_score_most ?? 0) - (a.chance_to_score_most ?? 0));
  const top = ranked[0];
  const topChance = top.chance_to_score_most ?? 0;
  const clear = topChance >= CLEAR_START;
  const max = Math.max(...playing.map((e) => e.projection?.range?.ceiling ?? e.projection?.projected_ppr ?? 0)) * 1.04;

  return (
    <>
      <div className="verdict">
        <p className="section-label">{clear ? "Start" : "Lean"}</p>
        <p className="verdict-name">{top.player.player_name}</p>
        <p className="verdict-body">
          Scores the most in <strong className="tabular">{percent(topChance)}</strong> of simulated weeks
          {clear ? "." : ", close enough that a hunch or late news should decide it."}
        </p>
      </div>

      <ol className="compare-grid" style={{ gridTemplateColumns: `repeat(${entries.length}, minmax(0, 1fr))` }}>
        {entries.map((entry) => {
          const p = entry.projection;
          const isTop = entry.player.player_id === top.player.player_id;
          return (
            <li key={entry.player.player_id} className="compare-card" data-top={isTop}>
              <Link className="compare-head" href={`/?player_id=${encodeURIComponent(entry.player.player_id)}`}>
                <Bobblehead team={getTeam(entry.player.team)} size={56} still={!isTop} />
                <span className="pos-tag">{entry.player.position}</span>
                <span className="compare-name">{entry.player.player_name}</span>
                <span className="compare-meta">
                  {entry.player.team}
                  {p ? ` vs ${p.opponent}` : ""}
                </span>
              </Link>

              {p ? (
                <dl className="compare-stats">
                  <div>
                    <dt>Projected</dt>
                    <dd className="compare-ppr tabular">{p.projected_ppr.toFixed(1)}</dd>
                  </div>
                  {p.range && (
                    <div>
                      <dt>Floor – ceiling</dt>
                      <dd>
                        <span className="range-cell">
                          <span className="range-end tabular">{p.range.floor.toFixed(0)}</span>
                          <RangeBar range={p.range} value={p.projected_ppr} max={max} />
                          <span className="range-end tabular">{p.range.ceiling.toFixed(0)}</span>
                        </span>
                      </dd>
                    </div>
                  )}
                  {p.matchup && (
                    <div>
                      <dt>Matchup</dt>
                      <dd title={matchupSentence(p.matchup)}>
                        {matchupTone(p.matchup)}{" "}
                        <span className="muted">
                          ({ordinal(p.matchup.rank)} vs {p.matchup.position})
                        </span>
                      </dd>
                    </div>
                  )}
                  <div>
                    <dt>Scores the most</dt>
                    <dd>
                      <span className="ppr-cell chance-cell">
                        <span className="ppr-bar" aria-hidden="true">
                          <span style={{ width: percent(entry.chance_to_score_most ?? 0) }} />
                        </span>
                        <span className="ppr-value tabular">{percent(entry.chance_to_score_most ?? 0)}</span>
                      </span>
                    </dd>
                  </div>
                </dl>
              ) : (
                <p className="compare-bye">
                  {entry.unavailable
                    ? `Not expected to play: ${entry.unavailable}.`
                    : "No projection this week (likely a bye)."}
                </p>
              )}
            </li>
          );
        })}
      </ol>

      <p className="table-note">
        Each simulated week gives every player one of the misses this model actually made this season on projections
        of a similar size at the same position, then sees who finished first. It treats the players as independent,
        so teammates&apos; odds are only approximate.
      </p>
    </>
  );
}
