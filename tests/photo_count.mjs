// Run from the project root with Node 22+ and jsdom in tmp/layout-test.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {resolve} from 'node:path'
import {test} from 'node:test'

const {JSDOM} = createRequire(resolve('tmp/layout-test/package.json'))('jsdom')
const source = readFileSync('frontend/console.js','utf8')
const {default: render} = await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'))
const names = JSON.parse(readFileSync('annotations/classes.json','utf8'))
const {window} = new JSDOM(readFileSync('frontend/console.html','utf8'))
globalThis.document = window.document
globalThis.Image = window.Image
globalThis.matchMedia = () => ({matches:true})
window.HTMLElement.prototype.scrollIntoView = () => {}
window.HTMLImageElement.prototype.decode = async () => {}
window.HTMLDialogElement.prototype.showModal = function(){ this.open=true }
window.HTMLDialogElement.prototype.close = function(){ this.open=false }
let csv
window.HTMLAnchorElement.prototype.click = function(){ csv=fetch(this.href).then(r=>r.text()) }
const $ = sel => document.querySelector(sel)
async function drop(stage,type='image/png',size=1){
  const blob=new Blob(['x'],{type})
  if(size>1) Object.defineProperty(blob,'size',{value:size})
  $('#'+stage+' .zone').ondrop({preventDefault(){},dataTransfer:{files:[blob]}})
  await Promise.resolve()
}

test('Manual review, signed differences, noncancelling totals, export and reset',async()=>{
  render({parentElement:document,data:{names,running:false}})
  assert.equal($('#verdict').hidden,true)
  assert.match($('#hint').textContent,/before photo/)
  await drop('before','text/plain')
  assert.equal($('#verdict').hidden,false)
  assert.equal($('#hint').textContent,'')
  assert.match($('.message').textContent,/Unsupported/)
  await drop('before','image/png',201*1024*1024)
  assert.match($('.message').textContent,/200 MB/)
  await drop('before')
  await drop('after')
  assert.ok($('#s-before').classList.contains('done'))
  const first = $('.row')
  const second = first.nextElementSibling
  first.querySelector('input').nextElementSibling.click()
  second.querySelector('input[data-stage=after]').nextElementSibling.click()
  $('#zeros').click()
  assert.equal(first.querySelector('.delta').textContent,'−1')
  assert.equal(second.querySelector('.delta').textContent,'+1')
  assert.match($('.message').textContent,/1 missing.*1 extra/)
  assert.equal($('#export').hidden,false)
  $('#export').click()
  assert.match(await csv,/Bowl,1,0,-1/)
  first.querySelector('input[data-stage=after]').nextElementSibling.click()
  second.querySelector('input').nextElementSibling.click()
  assert.match($('.message').textContent,/All counts match/)
  await drop('after')
  assert.equal(first.querySelector('input').value,'1')
  assert.equal(first.querySelector('input[data-stage=after]').value,'')
  assert.equal($('#export').hidden,true)
  $('#clear').click()
  $('#discard').click()
  assert.equal($('.filled'),null)
  assert.equal(first.querySelector('input').value,'')
})
