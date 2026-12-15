"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import Bobblehead from "@/components/Bobblehead";
import { RequestError } from "@/components/StatusMessage";
import WeekSelect from "@/components/WeekSelect";
import { SEASON, getMatchups, getWeeks, type Matchups } from "@/lib/api";
import { ordinal, signed } from "@/lib/insights";
import { parseWeek } from "@/lib/params";
import { getTeam, isKnownTeam } from "@/lib/teams";
import { useRequest } from "@/lib/useRequest";

const POSITION_NAMES = { QB: "Quarterbacks", RB: "Running backs", WR: "Wide receivers", TE: "Tight ends" } as const;

// The URL (?week=) is the source of truth, so a week's matchups can be shared.
export default function MatchupsView() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const urlWeek = parseWeek(params.get("week"));

  const weeks = useRequest("weeks", getWeeks);
  const weeksData = weeks.state.status === "success" ? weeks.state.data : null;
  const matchups = useRequest(`matchups:${urlWeek}`, (signal) => getMatchups(urlWeek ?? undefined, signal));
  const data = matchups.state.status === "success" ? matchups.state.data : null;
  const week = urlWeek ?? data?.week ?? weeksData?.default_week ?? null;

  return (
    <>
      <header className="page-header">
        <p className="page-eyebrow">
          {SEASON} season{week ? ` · Week ${week}` : ""}
        </p>
        <h1 className="page-title">Best matchups</h1>
        <p className="page-subtitle">
          The five softest defenses each position faces this week, ranked by fantasy points allowed per game so far.
        </p>
      </header>

      <div className="rankings-controls">
        <nav className="jump-links" aria-label="Jump to position">
          {(["QB", "RB", "WR", "TE"] as const).map((p) => (
            <a key={p} href={`#matchups-${p}`} className="segmented-item">
              {p}
            </a>
          ))}
        </nav>
        <WeekSelect
          weeks={weeksData?.weeks ?? null}
          value={week}
          onChange={(w) => router.replace(`${pathname}?week=${w}`, { scroll: false })}
        />
      </div>

      {matchups.state.status === "error" && <RequestError error={matchups.state.error} onRetry={matchups.retry} />}
      {matchups.state.status === "loading" && <div className="card skeleton-compare" aria-busy="true" />}
      {data && <MatchupList data={data} />}
    </>
  );
}

function MatchupList({ data }: { data: Matchups }) {
  return (
    <>
      {data.positions.map(({ position, league_average, matchups }) => {
        const max = Math.max(league_average, ...matchups.map((m) => m.ppr_allowed_per_game)) * 1.05;
        return (
          <section key={position} id={`matchups-${position}`} className="panel matchup-section">
            <div className="gamelog-head">
              <h2 className="board-title">{POSITION_NAMES[position]}</h2>
              <ul className="legend" aria-hidden="true">
                <li>
                  <span className="legend-swatch legend-actual" /> Allowed per game
                </li>
                <li>
                  <span className="legend-swatch legend-projected legend-vertical" /> League average,{" "}
                  {league_average.toFixed(1)}
                </li>
              </ul>
            </div>

            <ol className="matchup-list">
              {matchups.map((m, i) => {
                const defense = getTeam(m.opponent);
                return (
                  <li key={`${m.team}-${m.opponent}`} className="matchup-row">
                    <span className="board-rank tabular">{i + 1}</span>

                    <div className="matchup-game">
                      <p className="matchup-teams">
                        {m.team} <span className="muted">vs</span> {m.opponent}
                      </p>
                      <p className="matchup-detail">
                        {isKnownTeam(m.opponent) ? defense.name : m.opponent} allow the {ordinal(m.rank)}-most to{" "}
                        {position}s
                      </p>
                    </div>

                    <div className="matchup-allowed">
                      <span
                        className="allowed-bar"
                        role="img"
                        aria-label={`${m.ppr_allowed_per_game.toFixed(1)} PPR allowed per game, league average ${league_average.toFixed(1)}`}
                      >
                        <span className="allowed-fill" style={{ width: `${(m.ppr_allowed_per_game / max) * 100}%` }} />
                        <span className="allowed-avg" style={{ left: `${(league_average / max) * 100}%` }} />
                      </span>
                      <span className="matchup-numbers tabular">
                        <span className="board-value">{m.ppr_allowed_per_game.toFixed(1)}</span>
                        <span className="board-detail">{signed(m.ppr_allowed_per_game - league_average)} vs avg</span>
                      </span>
                    </div>

                    <ul className="matchup-players" aria-label="Projected players in this matchup">
                      {m.players.map((p) => (
                        <li key={p.player.player_id}>
                          <Link
                            className="matchup-player"
                            href={`/?player_id=${encodeURIComponent(p.player.player_id)}&week=${data.week}`}
                          >
                            <Bobblehead team={getTeam(p.player.team)} size={24} still />
                            <span className="matchup-player-name">{p.player.player_name}</span>
                            <span className="matchup-player-ppr tabular">{p.projected_ppr.toFixed(1)}</span>
                          </Link>
                        </li>
                      ))}
                    </ul>
                  </li>
                );
              })}
            </ol>
          </section>
        );
      })}

      <p className="method-note">
        Points allowed counts every PPR point scored by a position against that defense this season, divided by the
        games it has played. It is a raw rate: it does not adjust for the offenses a defense has already faced. The
        players listed are the offense&apos;s top projections at the position this week.
      </p>
    </>
  );
}
