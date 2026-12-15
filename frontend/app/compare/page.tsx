import type { Metadata } from "next";
import { Suspense } from "react";
import CompareView from "./CompareView";

export const metadata: Metadata = { title: "Start / Sit · Fantasy Projections" };

// useSearchParams in CompareView needs a Suspense boundary for static rendering.
export default function Page() {
  return (
    <Suspense>
      <CompareView />
    </Suspense>
  );
}
