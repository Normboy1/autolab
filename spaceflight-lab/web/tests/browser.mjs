// Opens the real page in Chrome, checks what it shows, and takes pictures.   node tests/browser.mjs [folder for pictures]
// Starts its own laboratory with stored data at a fixed time, so that every run shows the same.
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { chromium } from "playwright-core";

const out = process.argv[2] ?? "../out", root = new URL("../../", import.meta.url).pathname.replace(/^\/([A-Z]:)/, "$1");
mkdirSync(out, { recursive: true });
const port = 8391;
const lab = spawn(process.env.PYTHON ?? "python3", ["-m", "spacelab_ground", "--offline", "--port", port, "--start", "2026-12-30T09:20:00"], { cwd: `${root}ground`, stdio: "inherit" });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const problems = [];
const check = (good, what) => {
  console.log(`${good ? "ok  " : "FAIL"} ${what}`);
  if (!good) problems.push(what);
};
let browser;
try {
  browser = await chromium.launch({ channel: "chrome", args: ["--use-angle=default", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: 1500, height: 1180 } });
  page.on("pageerror", (e) => problems.push(`error in the page: ${e.message}`));
  page.on("console", (m) => ["error", "warning"].includes(m.type()) && !/GPU stall|GL Driver/.test(m.text()) && problems.push(`console: ${m.text()}`));
  for (let i = 0; ; i++) {
    try {
      await page.goto(`http://localhost:${port}`);
      break;
    } catch (e) {
      if (i > 20) throw e;
      await wait(300);
    }
  }
  await page.getByText("The computed space station is").waitFor({ timeout: 15000 });
  check((await page.locator(".objects tbody tr").count()) === 4, "four objects in orbit");
  check(await page.getByText("Simulated time").isVisible(), "says that the time is not live");
  const km = Number((await page.locator(".check b").textContent()).split(" ")[0]);
  check(km > 0 && km < 5, `the station is ${km} km from NASA's trajectory`);
  check((await page.locator(".kind.simulated").count()) >= 5, "simulated values are marked");
  await page.getByRole("button", { name: "600×" }).click();
  await wait(9000);
  await page.getByLabel("Lose solar array string 2").click(); // it is ticked when the ground station confirms, not before
  await page.getByText("Array string 2 gives no current in sunlight").waitFor({ timeout: 15000 });
  check(true, "the fault shows in the events");
  await page.getByText("1 fault found by the spacecraft").waitFor({ timeout: 5000 });
  check(true, "and in the line at the top");
  await wait(5000);
  await page.getByRole("button", { name: "1×", exact: true }).click();
  await wait(1500);
  check((await page.locator(".chart polyline").count()) === 7, "seven lines in four charts");
  await page.screenshot({ path: `${out}/overview.png` });
  await page.screenshot({ path: `${out}/full.png`, fullPage: true });
  for (const [name, file] of [["Space station", "station"], ["Hubble", "hubble"], ["LabSat-1", "labsat"]]) {
    await page.locator(".views").getByRole("button", { name }).click();
    await wait(1800);
    await page.locator(".scene").screenshot({ path: `${out}/${file}.png` });
  }
  await page.setViewportSize({ width: 420, height: 900 });
  await wait(500);
  check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "fits a narrow screen");
  await page.screenshot({ path: `${out}/narrow.png` });
  await page.setViewportSize({ width: 1500, height: 1180 });
  await page.getByRole("button", { name: "Restart" }).click();
  await wait(2500);
  check(!(await page.getByLabel("Lose solar array string 2").isChecked()), "a restart removes the fault");
} catch (e) {
  problems.push(String(e));
} finally {
  await browser?.close();
  lab.kill();
}
for (const p of problems) console.log(`PROBLEM ${p}`);
process.exit(problems.length ? 1 : 0);
