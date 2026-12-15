import type { Metadata } from "next";
import AccuracyView from "./AccuracyView";

export const metadata: Metadata = { title: "Track Record · Fantasy Projections" };

export default function Page() {
  return <AccuracyView />;
}
