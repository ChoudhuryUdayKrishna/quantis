const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({channel: "chrome", headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1490, height: 1050}});
    page.setDefaultTimeout(80000);
    await page.goto("http://127.0.0.1:8501");
    await page.getByText("Portfolio laboratory", {exact: true}).first().click();
    await page.getByText("Cumulative return after costs").waitFor();
    await page.locator(".js-plotly-plot").first().waitFor();
    await page.getByText("Stop", {exact: true}).waitFor({state:"hidden"}); await page.waitForTimeout(700);
    console.log((await page.locator("body").innerText()).slice(0,1400));
    await page.screenshot({path:"docs/portfolio.png"});
    for (const [tab,heading] of [["Allocation","Inspect an optimization"],
      ["Portfolio risk","Daily portfolio losses"],["Execution","Rebalance history"]]) {
      await page.getByRole("tab",{name:tab,exact:true}).click();
      await page.getByText(heading,{exact:false}).first().waitFor();
      console.log(tab,"renders");
    }
    const [file] = await Promise.all([
      page.waitForEvent("download"),
      page.getByText("Download experiment ZIP", {exact:true}).click()
    ]);
    await file.saveAs("docs/example/portfolio.zip");
    console.log("Downloaded experiment");
    if (await page.locator('[data-testid="stException"]').count()) throw Error("Streamlit exception");
  } finally {
    await browser.close();
  }
})();
