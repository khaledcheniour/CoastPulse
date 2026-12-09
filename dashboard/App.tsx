import { useState } from "react";
import { OverviewPage } from "./pages/OverviewPage";
import { AutomlPage } from "./pages/AutomlPage";

type Page = "overview" | "automl";
const PAGES: [Page, string][] = [["overview", "Coastal risk"], ["automl", "AutoML agent"]];

export default function App() {
  const [page, setPage] = useState<Page>(() => (location.hash === "#automl" ? "automl" : "overview"));
  const go = (p: Page) => { setPage(p); history.replaceState(null, "", p === "automl" ? "#automl" : "#"); };
  const nav = (
    <nav className="nav">
      {PAGES.map(([p, label]) => <button key={p} className={page === p ? "on" : ""} onClick={() => go(p)}>{label}</button>)}
    </nav>
  );
  return page === "automl" ? <AutomlPage nav={nav} /> : <OverviewPage nav={nav} />;
}
