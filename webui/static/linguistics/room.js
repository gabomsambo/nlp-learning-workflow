import { mountVowels } from './vowels.js';
import { mountBapa } from './bapa.js';
import { mountShift } from './shift.js';
import { mountPuzzles } from './puzzles.js';
import { mountSentences } from './sentences.js';
import { mountHistory } from './history.js';
import { mountCurriculum } from './curriculum.js';
import { mountFieldNotes } from './field-notes.js';
const dailyCore=window.LinguisticsDailyCore;
const dataNode=document.getElementById('linguistics-data');
const room=document.getElementById('linguistics-room');
function safeGet(key){try{return window.localStorage.getItem(key);}catch(e){return null;}}
function safeSet(key,value){try{window.localStorage.setItem(key,value);return true;}catch(e){return false;}}
async function start(){
 let data;
 try{const response=await fetch('/static/linguistics/content.json',{cache:'no-cache'});if(!response.ok)throw new Error('Content could not be loaded.');data=await response.json();}
 catch(error){room.innerHTML='<p class="callout callout-warn">The linguistics activities could not be loaded. Refresh to try again.</p>';return;}
 const today=dailyCore.localDateKey(new Date()),doneKey='nlp:linguistics:done:'+today;
 const title=document.getElementById('daily-title'),prompt=document.getElementById('daily-prompt'),source=document.getElementById('daily-source'),open=document.getElementById('daily-open'),mark=document.getElementById('daily-mark'),another=document.getElementById('daily-another'),doneText=document.getElementById('daily-done');
 let offset=0;
 const requestedId=new URLSearchParams(location.search).get('item');
 if(requestedId){const requestedIndex=data.items.findIndex(item=>item.id===requestedId);if(requestedIndex>=0){const baseIndex=data.items.findIndex(item=>item.id===dailyCore.pickForDate(data.items,today,0).id);offset=(requestedIndex-baseIndex+data.items.length)%data.items.length;}}
 function renderDaily(){const item=dailyCore.pickForDate(data.items,today,offset);title.textContent=item.title;prompt.textContent=item.prompt;source.replaceChildren();(item.sources||[]).forEach((ref,index)=>{if(index)source.append(' · ');const a=document.createElement('a');a.href=ref.url;a.target='_blank';a.rel='noreferrer';a.textContent=ref.title;source.append(a);});
  const links={'vowel-field':'#toy-vowels','bp-lab':'#toy-bapa','vowel-shift':'#toy-shift','morphology-puzzle':'#toy-puzzles','word-history':'#toy-history','two-readings':'#toy-sentences'};
  const toyNames={'vowel-field':'vowel field','bp-lab':'b/p experiment','vowel-shift':'vowel shift','morphology-puzzle':'word puzzle','word-history':'word history','two-readings':'odd sentence'};
  open.href='/linguistics/?item='+encodeURIComponent(item.id)+(links[item.toy]||'#toy-puzzles');open.textContent='Try this in '+(toyNames[item.toy]||'the puzzle');open.onclick=()=>{setTimeout(()=>{if(item.setting.puzzle){const puzzle=document.querySelector('[data-puzzle]');if(puzzle.value!==item.setting.puzzle){puzzle.value=item.setting.puzzle;puzzle.dispatchEvent(new Event('change'));}}if(item.setting.history){const history=document.querySelector('[data-history]');if(history.value!==item.setting.history){history.value=item.setting.history;history.dispatchEvent(new Event('change'));}}if(item.setting.sentence){const sentence=document.querySelector('[data-sentence]');if(sentence.value!==item.setting.sentence){sentence.value=item.setting.sentence;sentence.dispatchEvent(new Event('change'));}}if(item.toy==='bp-lab'){const range=document.querySelector('[data-delay]');range.value=item.setting.delay;range.dispatchEvent(new Event('input'));}},0);};
  const isDone=safeGet(doneKey)==='1';mark.disabled=isDone;mark.textContent=isDone?'Done today':'I did this';doneText.textContent=isDone?'Done today. See you tomorrow.':'Five minutes, whenever it fits.';
 }
 mark.addEventListener('click',()=>{safeSet(doneKey,'1');renderDaily();});another.addEventListener('click',()=>{offset=(offset+1)%data.items.length;renderDaily();});renderDaily();
 const active=dailyCore.pickForDate(data.items,today,offset);
 mountVowels(document.querySelector('[data-vowels]'),active.toy==='vowel-field'?active.setting:null);
 mountBapa(document.querySelector('[data-bapa]'),active.toy==='bp-lab'?active.setting:null);
 mountShift(document.querySelector('[data-shift]'),active.toy==='vowel-shift'?active.setting:null);
 mountPuzzles(document.querySelector('[data-puzzles]'),data,active.toy==='morphology-puzzle'?active.setting:null);
 mountHistory(document.querySelector('[data-history-toy]'),data,active.toy==='word-history'?active.setting:null);
 mountSentences(document.querySelector('[data-sentences]'),data,active.toy==='two-readings'?active.setting:null);
 mountCurriculum(data);
 mountFieldNotes(data);
 document.querySelectorAll('.ling-kind-count').forEach(el=>{el.textContent=String(data.items.filter(item=>item.kind===el.dataset.kind).length);});
}
start();
