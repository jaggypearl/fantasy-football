import type { HistoryWeek } from "@/lib/api";

const LAST_WEEK = 18;
const W = 640;
const H = 150;
const PAD = { top: 10, right: 4, bottom: 22, left: 26 };
const PLOT_W = W - PAD.left - PAD.right;
const PLOT_H = H - PAD.top - PAD.bottom;
const COL = PLOT_W / LAST_WEEK;
const BAR = Math.min(22, COL * 0.62);

function niceMax(value: number): number {
  return Math.max(10, Math.ceil(value / 10) * 10);
}

function describe(w: HistoryWeek): string {
  const parts = [`Week ${w.week}${w.opponent ? ` vs ${w.opponent}` : ""}`];
  if (w.projected_ppr !== null) parts.push(`projected ${w.projected_ppr.toFixed(1)}`);
  if (w.status === "played" && w.actual_ppr !== null) parts.push(`scored ${w.actual_ppr.toFixed(1)}`);
  if (w.status === "did_not_play") parts.push("did not play");
  if (w.status === "upcoming") parts.push("upcoming");
  return parts.join(", ");
}

// The season so far and still to come: a bar for each game played, a tick for what the model projected
// before it, and an outlined bar for each upcoming projection.
export default function GameLog({ history }: { history: HistoryWeek[] }) {
  const byWeek = new Map(history.map((w) => [w.week, w]));
  const top = niceMax(Math.max(...history.map((w) => Math.max(w.projected_ppr ?? 0, w.actual_ppr ?? 0))));
  const y = (v: number) => PAD.top + PLOT_H - (Math.max(0, v) / top) * PLOT_H;
  const x = (week: number) => PAD.left + (week - 1) * COL + COL / 2;
  const grid = [top / 2, top];

  const graded = history.filter((w) => w.status === "played" && w.projected_ppr !== null && w.actual_ppr !== null);
  const beat = graded.filter((w) => (w.actual_ppr as number) > (w.projected_ppr as number)).length;
  const avg = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

  return (
    <section className="gamelog" aria-label="Season game log">
      <div className="gamelog-head">
        <h3 className="section-label">Season</h3>
        <ul className="legend" aria-hidden="true">
          <li>
            <span className="legend-swatch legend-actual" /> Scored
          </li>
          <li>
            <span className="legend-swatch legend-projected" /> Projected
          </li>
          <li>
            <span className="legend-swatch legend-upcoming" /> Upcoming
          </li>
        </ul>
      </div>

      <svg className="gamelog-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Projected and actual PPR by week">
        {grid.map((v) => (
          <g key={v}>
            <line className="chart-grid" x1={PAD.left} x2={W - PAD.right} y1={y(v)} y2={y(v)} />
            <text className="chart-axis" x={PAD.left - 6} y={y(v)} dy="0.32em" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <line className="chart-baseline" x1={PAD.left} x2={W - PAD.right} y1={y(0)} y2={y(0)} />

        {Array.from({ length: LAST_WEEK }, (_, i) => i + 1).map((week) => {
          const w = byWeek.get(week);
          const cx = x(week);
          return (
            <g key={week} className="gamelog-week">
              {w && <title>{describe(w)}</title>}
              {/* Hit target wider than the marks, so the tooltip is easy to find. */}
              <rect x={cx - COL / 2} y={PAD.top} width={COL} height={PLOT_H} fill="transparent" />
              {w?.status === "played" && w.actual_ppr !== null && (
                <rect
                  className="gamelog-actual"
                  x={cx - BAR / 2}
                  y={y(w.actual_ppr)}
                  width={BAR}
                  height={Math.max(1, y(0) - y(w.actual_ppr))}
                  rx={2}
                />
              )}
              {w?.status === "upcoming" && w.projected_ppr !== null && (
                <rect
                  className="gamelog-upcoming"
                  x={cx - BAR / 2 + 0.75}
                  y={y(w.projected_ppr)}
                  width={BAR - 1.5}
                  height={Math.max(1, y(0) - y(w.projected_ppr))}
                  rx={2}
                />
              )}
              {w && w.status !== "upcoming" && w.projected_ppr !== null && (
                <line
                  className="gamelog-projected"
                  x1={cx - BAR / 2 - 3}
                  x2={cx + BAR / 2 + 3}
                  y1={y(w.projected_ppr)}
                  y2={y(w.projected_ppr)}
                />
              )}
              {w?.status === "did_not_play" && (
                <text className="chart-axis" x={cx} y={y(0) - 6} textAnchor="middle">
                  DNP
                </text>
              )}
              <text className="chart-axis" x={cx} y={H - 6} textAnchor="middle">
                {week}
              </text>
            </g>
          );
        })}
      </svg>

      {graded.length > 0 && (
        <p className="gamelog-summary">
          Beat the projection in {beat} of {graded.length} graded {graded.length === 1 ? "game" : "games"}, averaging{" "}
          <strong className="tabular">{avg(graded.map((w) => w.actual_ppr as number)).toFixed(1)}</strong> against{" "}
          <strong className="tabular">{avg(graded.map((w) => w.projected_ppr as number)).toFixed(1)}</strong> projected.
        </p>
      )}
    </section>
  );
}
