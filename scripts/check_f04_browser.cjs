// Start the standalone F04 lesson, then run node scripts/check_f04_browser.cjs.
const { chromium } = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")

async function main() {
  const browser = await chromium.launch({ channel: "chrome", headless: true })
  try {
    const page = await browser.newPage({viewport: {width: 1330, height: 900}})
    const errors = []
    page.on("pageerror", e => errors.push(e.message))
    page.on("response", r => { if (r.status() >= 400) errors.push(r.url()) })
    page.setDefaultTimeout(7500)
    const has = (sel, text) => page.locator(sel).filter({hasText: text}).first().waitFor()
    const download = async id => {
      const file = page.waitForEvent("download")
      await page.click("#" + id)
      return fs.readFile(await (await file).path(), "utf8")
    }
    const choose = async value => {
      await page.check('#answer input[value="' + value + '"]')
      await page.click("#check")
      await page.locator("#feedback .result").waitFor()
    }
    const shot = async name => {
      await page.mouse.move(5,5)
      await page.locator('.adjust .irs-handle[style*="left"]:visible').waitFor()
      await page.evaluate(() => window.scrollTo(0,0))
      await page.screenshot({path: "output/f04-" + name + ".png", animations: "disabled"})
    }
    await fs.mkdir("output", {recursive: true})
    await page.goto(process.env.F04_URL || "http://127.0.0.1:8735/")
    const mode = async (id, title) => {
      await page.locator("#mode input[value=" + id + "] + span").click()
      await has("#chart_title", title)
    }
    const change = async (id, value) => {
      await page.click("#" + id)
      await has("#current", value)
    }
    const csv = async () => (await download("ledger_csv")).trim().split("\n").slice(1)
      .map(row => row.split(",").map(Number))
    await has("#meaning", "4 equally likely sequences")
    assert.equal(await page.locator("html").getAttribute("lang"), "en")
    assert.deepEqual(await page.locator(".plot:visible .probability").allTextContents(),
                     ["25%","50%","25%"])
    assert.equal(await page.locator("#check").isEnabled(), false)
    const notebook = JSON.parse(await download("notebook"))
    assert.match(notebook.cells[0].source[0], /F04/)
    assert.deepEqual((await csv())[1], [2,1,1,2000,2,.5])
    await page.waitForFunction(() => {
      const handle = document.querySelector("#fixed").parentElement.querySelector(".irs-handle")
      return parseFloat(handle.style.left) > 50
    })
    await shot("desktop")
    await page.click("#notes")
    await has(".modal-body","Panjer")
    await page.getByText("Back to the experiment").click()
    await change("more","3")
    await page.locator("#more:disabled").waitFor()
    await has("#ledger","37.5%")
    await change("less","2")
    await change("less","1")
    await change("less","0")
    await page.locator("#less:disabled").waitFor()
    await has(".plot:visible .probability","100%")
    assert.deepEqual(await csv(), [[0,0,0,0,1,1]])
    await choose("two")
    await has(".retry","three €500")
    await page.click("#reset")
    await has("#meaning", "4 equally likely sequences")
    await choose("both")
    await has(".success","Correct")
    await page.click("#compare")
    await has("#ledger","15.7891%")
    await has("#answer-label","one claim")
    assert.equal(await page.locator("#answer input:checked").count(),0)
    const products = await csv()
    assert.deepEqual(products.map(r => r[1]), [1,3])
    assert(Math.abs(products[0][4]/products[1][4] - 6) < 1e-12)
    await shot("mixture")
    await page.locator(".plot:visible .inspect").nth(3).focus()
    await has(".plot:visible .amounts","15.79%")
    await change("more","€2,000")
    await has("#ledger","14.0974%")
    await change("less","€1,500")
    await choose("six")
    await has(".success","six times")
    await page.click("#compare")
    await has("#caption","1,341")
    await has("#ledger","€2,012.45")
    await has("#answer-label","swap dates")
    assert.equal(await page.locator("#ledger tbody tr").count(),11)
    assert.equal(await page.locator(".plot:visible .reference").count(),11)
    const start = await csv()
    assert.equal(start.length,10000)
    assert(start.every(([months,seed,i,s,b,t],j) => months === 12 && seed === 104 &&
      i === j+1 && s>=0 && b>=0 && t===500*s+1500*b))
    assert.equal(start.filter(r=>r[5]>4500).length,621)
    await shot("simulated")
    await page.locator(".plot:visible .inspect").first().focus()
    await has(".plot:visible .amounts","13.41% vs 13.53%")
    await change("less","6")
    await has("#caption","36.79%")
    await page.locator("#less:disabled").waitFor()
    for (const v of ["12","18","24"]) await change("more",v)
    await page.locator("#more:disabled").waitFor()
    await has("#caption","33.88%")
    await page.click("#draw")
    await has("#sample","105")
    const next = await csv()
    assert.equal(next[0][1],105)
    assert.equal(next[0][0],24)
    await choose("path")
    await has(".success","earlier ruin")
    await page.click("#reset")
    await has("#chart_title","Possible totals")
    await mode("sim","10,000 periods")
    await has("#caption","1,341")
    assert.deepEqual(await csv(),start)
    for (const width of [1024,820,600,390,320]) {
      await page.setViewportSize({width,height:844})
      for (const [id,title] of [["fixed","Possible totals"],["mix","One year of payments"],
                                ["sim","10,000 periods"]]) {
        await mode(id,title)
        await page.locator(".plot:visible").waitFor()
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
          document.querySelector("#ledger table").scrollWidth <= document.querySelector(".ledger").clientWidth))
        if (width === 390 && id === "mix") await shot("mobile")
      }
    }
    assert.deepEqual(await page.locator(".shiny-output-error:visible").allTextContents(),[])
    assert.deepEqual(errors,[])
    console.log("F04 passed. All three views, quiz, endpoints, redraw, reset, phone layout and downloads.")
  } finally {
    await browser.close()
  }
}
main().catch(e => { console.error(e); process.exitCode = 1 })
