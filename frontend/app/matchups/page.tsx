import type { Metadata } from "next";
import { Suspense } from "react";
import MatchupsView from "./MatchupsView";

export const metadata: Metadata = { title: "Matchups · Fantasy Projections" };

// useSearchParams in MatchupsView needs a Suspense boundary for static rendering.
export default function Page() {
  return (
    <Suspense>
      <MatchupsView />
    </Suspense>
  );
}
