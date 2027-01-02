// Run the linked unit, or supply a standalone code (e.g. I01).
const {chromium} = require("playwright")
const assert = require("node:assert/strict")
const fs = require("node:fs/promises")
const single = process.argv[2]
const codes = ["I01","I02"]
const results = ["46.612%","Period 1 = 11"]
const prefix = single || "BYCLAIMS"
const modes = {I01:["batch","lag"],I02:["memory","spend","coupling"]}
const answers = {batch:.25076529,lag:1.8}
async function main() {
  const browser = await chromium.launch({channel:"chrome", headless:true})
  const page = await browser.newPage({viewport:{width:1330,height:940}})
  const errors = []
  const shots = new Set()
  page.on("pageerror", e => errors.push(e.message))
  page.on("response", r => {if(r.status()>=400) errors.push(r.url())})
  page.setDefaultTimeout(14000)
  const click = id => page.click("#"+id)
  const download = async id => {
    await page.locator("#"+id+"[href]").waitFor()
    const [file] = await Promise.all([page.waitForEvent("download"), click(id)])
    return fs.readFile(await file.path(),"utf8")
  }
  async function checkWidth(width,code) {
    await page.setViewportSize({width,height:940})
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
       !document.querySelector(".shiny-output-error")),code+" at "+width)
    if([1330,390].includes(width) && !shots.has(code+width)) {
      shots.add(code+width)
      await page.mouse.move(2,2)
      await page.evaluate(()=>window.scrollTo(0,0))
      await page.screenshot({path:"output/"+prefix+"-"+code+"-"+width+".png",animations:"disabled"})
    }
  }
  try {
    await fs.mkdir("output",{recursive:true})
    if(single) assert(codes.includes(single))
    const port = single ? 8860+Number(single.slice(1)) : 8863
    await page.goto(process.env[prefix+"_URL"] || "http://127.0.0.1:"+port+"/")
    for(let i=1;i<=2;i++) {
      const code=codes[i-1]
      if(single && single!==code) continue
      await page.locator("#caption").filter({hasText:results[i-1]}).waitFor()
      assert((await page.title()).startsWith(code))
      assert.equal(await page.locator(".unit-nav").count(),single?0:1)
      if(!single) assert((await page.innerText(".unit-nav")).includes(i+" of 2"))
      await page.waitForFunction(()=>parseFloat(document.querySelector(".irs-handle").style.left)>0)
      for(const width of [1330,1024,820,600,390,320]) await checkWidth(width,code)
      await page.setViewportSize({width:1330,height:940})
      // Bootstrap ignores dismissal while the entrance transition is active.
      await page.evaluate(()=>document.addEventListener("shown.bs.modal",
        event=>event.target.setAttribute("data-ready","yes"), {once:true}))
      await click("notes")
      await page.locator(".modal[data-ready=yes]").filter({hasText:"Synthetic accounts"}).waitFor()
      await page.getByText("Back to the experiment").click()
      await page.locator(".modal-backdrop").waitFor({state:"detached"})
      await page.locator(".modal").waitFor({state:"hidden"})
      const books = "notebooks/validation/"
      const name = (await fs.readdir(books)).find(f=>f.startsWith(code.toLowerCase()+"_"))
      assert.equal(await download("notebook"),await fs.readFile(books+name,"utf8"))
      const names = new Set()
      for(const view of modes[code]){
        await page.locator('#mode input[value="'+view+'"]').check({force:true})
        await page.locator("#"+view).waitFor({state:"attached"})
        await page.waitForFunction(v=>document.querySelector("#current").innerText===v,
          {batch:"15", lag:"50", memory:"10", spend:"2,000", coupling:"10"}[view])
        await checkWidth(320,code)
        await checkWidth(1330,code)
        const before = await page.innerText("#current")
        await page.locator("#more:enabled").waitFor()
        await click("more")
        await page.waitForFunction(old=>document.querySelector("#current").innerText!==old,before)
        await click("less")
        await page.waitForFunction(old=>document.querySelector("#current").innerText===old,before)
        const rows=(await download("ledger_csv")).trim().split(/\r?\n/).slice(1)
        assert.equal(rows.filter(row=>row.endsWith(",1")).length,1)
        names.add(rows[0].split(",")[0])
        assert.equal(rows[0].split(",")[0],view)
        if(code==="I02") {
          assert.equal(await page.locator("#estimate,#check,#feedback,#answer,#advance,#problem,#reveal").count(),0)
          assert(!/exercise|quiz|worked solution|defend your|check calculation/i.test(await page.innerText("body")))
          await page.locator("#commentary").filter({hasText:"Open direction"}).waitFor()
          await page.locator("#commentary").filter({hasText:{memory:"family size",spend:"uniform margin",coupling:"variance exceeds"}[view]}).waitFor()
          assert.equal(await page.locator("main a[href*='math14234405']").count(),1)
          continue
        }
        const answer=answers[view]
        await page.fill("#estimate","NaN")
        await click("check")
        await page.locator("#feedback .retry").filter({hasText:"finite"}).waitFor()
        await page.fill("#estimate","-987")
        await click("check")
        await page.locator("#feedback .retry").filter({hasText:"Try again"}).waitFor()
        await page.fill("#estimate",String(answer))
        await click("check")
        await page.locator("#feedback .success").filter({hasText:"Correct"}).waitFor()
        await page.locator("#feedback summary").click()
        await page.locator("#feedback details[open] p").waitFor()
        await checkWidth(320,code)
        await checkWidth(1330,code)
        await click("more")
        await page.locator("#feedback .success").waitFor({state:"detached"})
        await click("reveal")
        await page.locator("#feedback .success").filter({hasText:"Solution"}).waitFor()
        await click("advance")
        await page.locator("#feedback .success").waitFor({state:"detached"})
      }
      assert.equal(names.size,modes[code].length)
      await click("reset")
      await page.locator("#caption").filter({hasText:results[i-1]}).waitFor()
      console.log(code,"passed")
      if(!single && i<2) await page.getByText("I02 →").click()
    }
    if(!single){
      await page.getByText("← I01").click()
      await page.locator("#caption").filter({hasText:results[0]}).waitFor()
      await page.locator(".unit-nav summary").click()
      await page.locator('.unit-index a[href="../i02/"]').click()
      await page.locator("#caption").filter({hasText:results[1]}).waitFor()
    }
    assert.deepEqual(errors,[])
  } catch(e) {
    console.error((await page.innerText("body")).slice(0,1600),errors)
    throw e
  } finally { await browser.close() }
}
main().catch(e=>{console.error(e);process.exitCode=1})
