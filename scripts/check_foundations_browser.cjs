// Start python -m ruin_theory.lessons foundations, then run with Node and Playwright.
const {chromium} = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")

// Optionally pass F09 or F10 for a standalone session.
const single = process.argv[2]
assert(!single || ["F09","F10"].includes(single))
async function main() {
  const browser = await chromium.launch({channel:"chrome", headless:true})
  const page = await browser.newPage({viewport:{width:1330,height:900}})
  const errors = []
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => {if(r.status()>=400) errors.push(r.url())})
  page.setDefaultTimeout(7500)
  const wait = (selector, text) => page.locator(selector).filter({hasText:text}).first().waitFor()
  const click = id => page.click("#"+id)
  const download = async id => {
    const file = page.waitForEvent("download")
    await click(id)
    return fs.readFile(await (await file).path(),"utf8")
  }
  const csv = async () => (await download("ledger_csv")).trim().split("\n").slice(1).map(s=>s.split(","))
  const choose = async value => {
    await page.check('#answer input[value="'+value+'"]')
    await click("check")
    await page.locator("#feedback .result").waitFor()
  }
  const shot = async name => {
    await page.mouse.move(2,2)
    await page.evaluate(()=>window.scrollTo(0,0))
    await page.screenshot({path:"output/"+name+".png",animations:"disabled"})
  }
  const sizes = async name => {
    for(const width of [1330,1024,820,600,390,320]) {
      await page.setViewportSize({width,height:width===1330?900:844})
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
       document.querySelectorAll(".shiny-output-error").length===0),name+" at "+width)
      if(width===1330 || width===390) await shot(name+(width===390?"-phone":""))
    }
    await page.setViewportSize({width:1330,height:900})
  }
  const id = i => "F"+String(i).padStart(2,"0")
  try {
    await fs.mkdir("output",{recursive:true})
    const port = single ? (single==="F09" ? 8740 : 8741) : 8742
    await page.goto(process.env[(single || "FOUNDATIONS")+"_URL"] || "http://127.0.0.1:"+port+"/")
    for(let i=1;i<=10;i++) {
      if(single && id(i)!==single) continue
      if(!single && i>1) await page.getByRole("link",{name:id(i)+" →",exact:true}).click()
      await wait(".eyebrow",id(i))
      await wait("#caption",/\w/)
      assert.equal(await page.locator("html").getAttribute("lang"),"en")
      assert.equal(await page.locator(".unit-index a").count(),single?0:9)
      assert((await page.title()).startsWith(id(i)))
      const nb=JSON.parse(await download("notebook"))
      assert(nb.cells[0].source[0].startsWith("# "+id(i)))
      await sizes((single?"single-":"unit-")+id(i))
      console.log(id(i),await page.locator("h1").innerText())
      if(i<9) continue
      await click("notes")
      await wait(".modal-body","Asmussen")
      await page.getByText("Back to the experiment").click()
      if (i===9) {
        await wait("#meaning","588 of 2,000")
        const prefix=await csv()
        assert.deepEqual(prefix.map(r=>+r[4]),[0,1,13,24,59,127,283,588])
        for(let j=0;j<7;j++) await click("less")
        await wait("#caption","Wilson misses")
        await wait("#caption","Clopper–Pearson contains")
        await choose("path")
        await click("compare")
        await wait("#caption","30.85%")
        assert((await csv()).every(row=>row[1]==="" && +row[4]===0 && +row[9]>0))
        await sizes("f09-zero")
        await click("more")
        await wait("#caption","16.84%")
        await choose("safe")
        await wait(".retry","Risk may be positive")
        await click("compare")
        await wait("#caption","20 of 20")
        await click("draw")
        await wait("#caption","19 of 20")
        assert.equal((await csv()).length,20)
        await sizes("f09-batches")
        await choose("repeat")
        await wait(".success","Correct")
        await click("reset")
        await wait("#meaning","588 of 2,000")
        assert.deepEqual(await csv(),prefix)
      } else {
        await wait("#caption","No annual alert")
        const rows=await csv()
        assert.deepEqual(["annual","monthly","continuous"].map(m=>rows.filter(r=>r[1]===m).length),[11,121,10])
        assert.deepEqual(["annual","monthly","continuous"].map(m=>rows.filter(r=>r[1]===m && +r[4]).length),[0,9,3])
        for(let j=0;j<3;j++) await click("more")
        await wait("#caption","Year 3 · 0")
        await choose("dates")
        await click("compare")
        await wait("#caption","Year 3 · 3")
        await sizes("f10-monthly")
        await click("more")
        await wait("#caption","Year 4 · 0")
        await choose("late")
        await click("compare")
        await wait("#caption","Year 4 · 1")
        await sizes("f10-claim")
        await choose("claims")
        await wait(".success","Correct")
        await click("reset")
        await wait("#caption","No annual alert")
        assert.deepEqual(await csv(),rows)
        assert.equal(await page.locator("#draw").isVisible(),false)
      }
    }
    if(single) {
      assert.deepEqual(errors,[])
      console.log(single,"passed standalone controls, phone layouts and downloads.")
      return
    }
    await page.getByRole("link",{name:"← F09"}).click()
    await wait("#meaning","588 of 2,000")
    await page.locator(".unit-nav summary").click()
    await page.locator(".unit-index a").first().click()
    await wait(".eyebrow","F01")
    await wait("#caption",/\w/)
    assert.deepEqual(errors,[])
    console.log("Passed F01 to F10, return navigation, controls, phone layouts and downloads.")
  } catch(e) {
    await shot("unit-failure")
    console.error((await page.locator("body").innerText()).slice(0,850),errors.slice(0,4))
    throw e
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1})
