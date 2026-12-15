"use client";

import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useRef } from "react";
import RankingsTable from "@/components/RankingsTable";
import SeasonTable from "@/components/SeasonTable";
import StatusMessage, { RequestError } from "@/components/StatusMessage";
import WeekSelect from "@/components/WeekSelect";
import {
  ApiError,
  POSITIONS,
  SEASON,
  getRankings,
  getSeasonRankings,
  getWeeks,
  isPosition,
  type Position,
} from "@/lib/api";
import { parseWeek } from "@/lib/params";
import { useRequest } from "@/lib/useRequest";

const LIMIT = 20;

const TABS = [
  { id: "week", label: "This week" },
  { id: "season", label: "Season" },
] as const;
type Tab = (typeof TABS)[number]["id"];

// The URL (?tab=, ?position=, ?week=) is the source of truth, so every view is shareable.
export default function RankingsView() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const tab: Tab = params.get("tab") === "season" ? "season" : "week";
  const positionParam = params.get("position")?.toUpperCase();
  const position: Position = isPosition(positionParam) ? positionParam : "QB";
  const urlWeek = parseWeek(params.get("week"));

  function navigate(next: { tab?: Tab; position?: Position; week?: number | null }) {
    const nextTab = next.tab ?? tab;
    const query = new URLSearchParams();
    if (nextTab !== "week") query.set("tab", nextTab);
    query.set("position", next.position ?? position);
    const nextWeek = next.week === undefined ? urlWeek : next.week;
    if (nextWeek !== null) query.set("week", String(nextWeek));
    router.replace(`${pathname}?${query}`, { scroll: false });
  }

  return (
    <>
      <header className="page-header">
        <p className="page-eyebrow">{SEASON} season</p>
        <h1 className="page-title">Power rankings</h1>
        <p className="page-subtitle">
          The top {LIMIT} at each position by projected PPR, grouped into tiers where the projections bunch up.
        </p>
      </header>

      <Tabs active={tab} onChange={(t) => navigate({ tab: t })} />

      <div id={`panel-${tab}`} role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {tab === "week" ? (
          <WeeklyRankings position={position} urlWeek={urlWeek} navigate={navigate} />
        ) : (
          <SeasonRankings position={position} navigate={navigate} />
        )}
      </div>
    </>
  );
}

function Tabs({ active, onChange }: { active: Tab; onChange: (tab: Tab) => void }) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});

  // Arrow keys move between tabs, as the ARIA tabs pattern expects.
  function onKeyDown(e: React.KeyboardEvent, index: number) {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    e.preventDefault();
    const next = TABS[(index + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length];
    onChange(next.id);
    refs.current[next.id]?.focus();
  }

  return (
    <div className="tabs" role="tablist" aria-label="Rankings period">
      {TABS.map((t, i) => (
        <button
          key={t.id}
          ref={(el) => {
            refs.current[t.id] = el;
          }}
          id={`tab-${t.id}`}
          type="button"
          role="tab"
          className="tab"
          aria-selected={t.id === active}
          aria-controls={`panel-${t.id}`}
          tabIndex={t.id === active ? 0 : -1}
          onClick={() => onChange(t.id)}
          onKeyDown={(e) => onKeyDown(e, i)}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

interface WeeklyProps {
  position: Position;
  urlWeek: number | null;
  navigate: (next: { position?: Position; week?: number | null }) => void;
}

function WeeklyRankings({ position, urlWeek, navigate }: WeeklyProps) {
  const weeks = useRequest("weeks", getWeeks);
  const rankings = useRequest(`${position}:${urlWeek}`, (signal) =>
    getRankings(position, urlWeek ?? undefined, LIMIT, signal),
  );

  const weeksData = weeks.state.status === "success" ? weeks.state.data : null;
  const data = rankings.state.status === "success" ? rankings.state.data : null;
  const week = urlWeek ?? data?.week ?? weeksData?.default_week ?? null;

  function retry() {
    if (weeks.state.status === "error") weeks.retry();
    rankings.retry();
  }

  const error = rankings.state.status === "error" ? rankings.state.error : null;

  return (
    <>
      <div className="rankings-controls">
        <PositionPicker position={position} onChange={(p) => navigate({ position: p, week })} />
        <WeekSelect weeks={weeksData?.weeks ?? null} value={week} onChange={(w) => navigate({ week: w })} />
      </div>

      <section aria-live="polite">
        {error instanceof ApiError && error.kind === "week_not_found" ? (
          <StatusMessage title={`No projections for week ${urlWeek ?? ""}`.trim()}>
            <button type="button" className="button" onClick={() => navigate({ week: null })}>
              Show the current week
            </button>
          </StatusMessage>
        ) : error ? (
          <RequestError error={error} onRetry={retry} />
        ) : (
          <>
            <RankingsTable rows={data?.rankings ?? null} skeletonRows={LIMIT} />
            <p className="table-note">
              Matchup is where the opponent ranks in PPR allowed per game to the position this season (1st allows the
              most). Floor and ceiling bound the middle 80% of how the model&apos;s similar projections turned out.
            </p>
          </>
        )}
      </section>
    </>
  );
}

function PositionPicker({ position, onChange }: { position: Position; onChange: (p: Position) => void }) {
  return (
    <div className="segmented" role="group" aria-label="Position">
      {POSITIONS.map((p) => (
        <button
          key={p}
          type="button"
          className="segmented-item"
          aria-pressed={p === position}
          onClick={() => onChange(p)}
        >
          {p}
        </button>
      ))}
    </div>
  );
}

function SeasonRankings({
  position,
  navigate,
}: {
  position: Position;
  navigate: (next: { position?: Position }) => void;
}) {
  const season = useRequest(`season:${position}`, (signal) => getSeasonRankings(position, LIMIT, signal));
  const data = season.state.status === "success" ? season.state.data : null;

  return (
    <>
      <div className="rankings-controls">
        <PositionPicker position={position} onChange={(p) => navigate({ position: p })} />
        {data && (
          <p className="controls-note">
            Weeks {data.from_week}–{data.to_week}
          </p>
        )}
      </div>
      <section aria-live="polite">
        {season.state.status === "error" ? (
          <RequestError error={season.state.error} onRetry={season.retry} />
        ) : (
          <>
            <SeasonTable rows={data?.rankings ?? null} skeletonRows={LIMIT} />
            <p className="table-note">
              Rest of season adds up each player&apos;s weekly projections from the upcoming week on, so a bye or a
              missing week counts as zero. So far /g is actual PPR per game played this season.
            </p>
          </>
        )}
      </section>
    </>
  );
}
