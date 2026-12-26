import type { Metadata } from "next";
import AccuracyView from "./AccuracyView";

export const metadata: Metadata = { title: "Model Accuracy · Fantasy Projections" };

export default function Page() {
  return <AccuracyView />;
}
