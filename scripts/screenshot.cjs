const {chromium} = require("playwright");
(async()=>{
 const browser=await chromium.launch({channel:"chrome",headless:true});
 try{
 const page=await browser.newPage({viewport:{width:1490,height:1050}});
 page.on("pageerror",error=>console.log(String(error)));
 await page.goto("http://127.0.0.1:8501");
 await page.locator('[data-testid=stPlotlyChart], [data-testid=stException], [data-testid=stAlert]').first().waitFor({timeout:90000});
 await page.waitForTimeout(1300);
 console.log((await page.locator("body").innerText()).slice(0,1200));
 await page.screenshot({path:"docs/dashboard.png"});
 }finally{await browser.close()}
})();
