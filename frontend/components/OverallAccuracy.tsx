"use client";

import Link from "next/link";
import { getTrackRecord } from "@/lib/api";
import { percent } from "@/lib/insights";
import { useRequest } from "@/lib/useRequest";

// The model's overall accuracy in one line, linking to the full record. Shows nothing until it loads,
// or if it can't: the projections don't depend on it.
export default function OverallAccuracy() {
  const record = useRequest("track-record", getTrackRecord);
  if (record.state.status !== "success") return <p className="overall-accuracy" aria-hidden="true" />;
  const { head_to_head: h2h, mae } = record.state.data.overall;
  if (!h2h || h2h.rate === null) return null;

  return (
    <p className="overall-accuracy">
      <Link href="/accuracy">
        <strong className="tabular">{percent(h2h.rate)}</strong> overall accuracy
      </Link>{" "}
      at picking the higher scorer of two players
      {mae !== null && <>, with an average miss of {mae.toFixed(1)} points</>}
    </p>
  );
}
