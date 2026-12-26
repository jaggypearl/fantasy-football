"use client";

import Link from "next/link";
import { RequestError } from "@/components/StatusMessage";
import { SEASON, getTrackRecord, type Miss, type TrackRecord } from "@/lib/api";
import { percent, signed } from "@/lib/insights";
import { useRequest } from "@/lib/useRequest";

export default function AccuracyView() {
  const record = useRequest("track-record", getTrackRecord);
  const data = record.state.status === "success" ? record.state.data : null;

  return (
    <>
      <header className="page-header">
        <p className="page-eyebrow">{SEASON} season</p>
        <h1 className="page-title">Model accuracy</h1>
        <p className="page-subtitle">
          Every finished week, graded: the last projection published before kickoff against what each player scored.
        </p>
      </header>

      {record.state.status === "error" && <RequestError error={record.state.error} onRetry={record.retry} />}
      {record.state.status === "loading" && <div className="card skeleton-compare" aria-busy="true" />}
      {data && <Record data={data} />}
    </>
  );
}

function Record({ data }: { data: TrackRecord }) {
  const { overall, test_2025: test } = data;
  const base = overall.baseline;
  const edge = base.model_mae !== null && base.baseline_mae !== null ? 1 - base.model_mae / base.baseline_mae : null;

  const h2h = overall.head_to_head;

  return (
    <>
      {h2h && h2h.rate !== null && <Headline h2h={h2h} />}

      <dl className="tiles">
        <div className="tile">
          <dt>Average miss</dt>
          <dd className="tile-value tabular">{overall.mae?.toFixed(2)}</dd>
          <p className="tile-note">
            PPR per player-game, {overall.n.toLocaleString()} games
            {test ? <> · {test.mae.toFixed(2)} on the 2025 test season</> : null}
          </p>
        </div>
        <div className="tile">
          <dt>Versus a simple average</dt>
          <dd className="tile-value tabular">
            {edge === null ? (
              "–"
            ) : (
              <>
                {Math.abs(edge * 100).toFixed(0)}%<span className="tile-unit">{edge >= 0 ? " better" : " worse"}</span>
              </>
            )}
          </dd>
          <p className="tile-note">
            {base.model_mae?.toFixed(2)} against {base.baseline_mae?.toFixed(2)} for each player&apos;s average so far,
            on the same {base.n.toLocaleString()} games
          </p>
        </div>
        <div className="tile">
          <dt>Inside the range</dt>
          <dd className="tile-value tabular">{overall.range.hit_rate === null ? "–" : percent(overall.range.hit_rate)}</dd>
          <p className="tile-note">
            of results landed between floor and ceiling (aiming for {percent(overall.range.coverage_target)}), each week
            using only earlier weeks
          </p>
        </div>
      </dl>

      <section className="panel">
        <div className="gamelog-head">
          <h2 className="section-label">Average miss by week</h2>
          <ul className="legend" aria-hidden="true">
            <li>
              <span className="legend-swatch legend-actual" /> Model
            </li>
            <li>
              <span className="legend-swatch legend-projected" /> Player&apos;s average so far
            </li>
          </ul>
        </div>
        <WeeklyChart data={data} />
        <p className="table-note">
          The small number under each week is how many days before kickoff that week&apos;s projection was made. Some
          weeks were projected well ahead, before the games in between were played, and those tend to miss by more.
        </p>
      </section>

      <section className="panel">
        <h2 className="section-label">By position</h2>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">Position</th>
                <th scope="col" className="num">
                  Games
                </th>
                <th scope="col" className="num">
                  Avg miss
                </th>
                <th scope="col" className="num col-hide-sm">
                  2025 test
                </th>
                <th scope="col" className="num" title="Average of actual minus projected">
                  Bias
                </th>
              </tr>
            </thead>
            <tbody>
              {data.by_position.map((row) => (
                <tr key={row.position}>
                  <td>
                    <span className="pos-tag">{row.position}</span>
                  </td>
                  <td className="num tabular">{row.n}</td>
                  <td className="num tabular strong">{row.mae?.toFixed(2)}</td>
                  <td className="num tabular muted col-hide-sm">{test?.by_position[row.position]?.toFixed(2) ?? "–"}</td>
                  <td className="num tabular">{row.bias === null ? "–" : signed(row.bias, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-note">
          Bias above zero means players scored more than projected on average. Quarterbacks score the most points, so
          their misses are the largest in raw points.
        </p>
      </section>

      {data.last_week.week !== null && (
        <section className="panel">
          <h2 className="section-label">Week {data.last_week.week}&apos;s biggest misses</h2>
          <div className="misses">
            <MissList title="Beat the projection" rows={data.last_week.beat} />
            <MissList title="Fell short" rows={data.last_week.fell_short} />
          </div>
        </section>
      )}

      <p className="method-note">
        How this is graded: a projection counts once its week is over. Players with no box score line that week (
        {overall.did_not_play.toLocaleString()} projected player-games, mostly backups and injured players) are left
        out, since the model projects a player on the assumption that he plays. Scores are standard PPR including
        fumbles and two-point conversions, which the model does not project.
      </p>
    </>
  );
}

// The one number to quote: given two players, how often the model ranks them the right way round.
function Headline({ h2h }: { h2h: NonNullable<TrackRecord["overall"]["head_to_head"]> }) {
  const bars = [
    { label: `Model, ${h2h.clear_gap}+ points apart`, rate: h2h.clear_rate, model: true },
    { label: "Model, every pair", rate: h2h.rate, model: true },
    { label: "Player's average so far", rate: h2h.baseline_rate, model: false },
    { label: "Coin flip", rate: 0.5, model: false },
  ];
  return (
    <section className="panel headline" aria-labelledby="headline-title">
      <div>
        <h2 id="headline-title" className="section-label">
          Overall accuracy
        </h2>
        <p className="headline-value tabular">{percent(h2h.rate ?? 0)}</p>
        <p className="headline-note">
          of the time the model picks the higher scorer, over {h2h.pairs.toLocaleString()} head-to-head pairs of players
          at the same position in the same week.
        </p>
      </div>
      <dl className="headline-bars">
        {bars.map(
          (bar) =>
            bar.rate !== null && (
              <div key={bar.label}>
                <dt>{bar.label}</dt>
                <dd>
                  <span className="ppr-bar" aria-hidden="true">
                    <span data-muted={!bar.model || undefined} style={{ width: percent(bar.rate) }} />
                  </span>
                  <span className="ppr-value tabular">{percent(bar.rate)}</span>
                </dd>
              </div>
            ),
        )}
      </dl>
    </section>
  );
}

function MissList({ title, rows }: { title: string; rows: Miss[] }) {
  return (
    <div className="miss-list">
      <h3 className="miss-title">{title}</h3>
      <ol>
        {rows.map((row) => (
          <li key={row.player.player_id}>
            <Link href={`/?player_id=${encodeURIComponent(row.player.player_id)}`} className="miss-name">
              {row.player.player_name}
            </Link>
            <span className="miss-meta">
              {row.player.position} · {row.player.team} vs {row.opponent}
            </span>
            <span className="miss-numbers tabular">
              {row.projected_ppr.toFixed(1)} → {row.actual_ppr.toFixed(1)}
              <span className="miss-diff">{signed(row.difference)}</span>
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

const W = 640;
const H = 190;
const PAD = { top: 12, right: 4, bottom: 36, left: 26 };

function WeeklyChart({ data }: { data: TrackRecord }) {
  const weeks = data.by_week;
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;
  const col = plotW / Math.max(1, weeks.length);
  const bar = Math.min(28, col * 0.56);
  const top = Math.max(6, Math.ceil(Math.max(...weeks.map((w) => Math.max(w.mae ?? 0, w.baseline_mae ?? 0)))) + 1);
  const y = (v: number) => PAD.top + plotH - (v / top) * plotH;
  const grid = [2, 4, 6].filter((v) => v < top);

  return (
    <svg className="gamelog-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Average miss by week, model and baseline">
      {grid.map((v) => (
        <g key={v}>
          <line className="chart-grid" x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
          <text className="chart-axis" x={PAD.left - 6} y={y(v)} dy="0.32em" textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      <line className="chart-baseline" x1={PAD.left} x2={W - PAD.right} y1={y(0)} y2={y(0)} />
      {weeks.map((w, i) => {
        const cx = PAD.left + i * col + col / 2;
        const label = `Week ${w.week}: model missed by ${w.mae?.toFixed(2)} on average over ${w.n} games; player average ${
          w.baseline_mae?.toFixed(2) ?? "n/a"
        }; projected ${w.days_before_kickoff ?? "?"} days before kickoff${
          w.range_hit_rate !== null ? `; ${percent(w.range_hit_rate)} inside the range` : ""
        }`;
        return (
          <g key={w.week} className="gamelog-week">
            <title>{label}</title>
            <rect x={cx - col / 2} y={PAD.top} width={col} height={plotH} fill="transparent" />
            {w.mae !== null && (
              <rect className="gamelog-actual" x={cx - bar / 2} y={y(w.mae)} width={bar} height={y(0) - y(w.mae)} rx={2} />
            )}
            {w.baseline_mae !== null && (
              <line
                className="gamelog-projected"
                x1={cx - bar / 2 - 4}
                x2={cx + bar / 2 + 4}
                y1={y(w.baseline_mae)}
                y2={y(w.baseline_mae)}
              />
            )}
            <text className="chart-axis" x={cx} y={H - 20} textAnchor="middle">
              {w.week}
            </text>
            {w.days_before_kickoff !== null && (
              <text className="chart-axis chart-axis-faint" x={cx} y={H - 6} textAnchor="middle">
                {w.days_before_kickoff}d
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
