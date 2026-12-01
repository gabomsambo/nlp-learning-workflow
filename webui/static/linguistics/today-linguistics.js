const core=window.LinguisticsDailyCore;
const link=document.querySelector('.today-linguistics');
if(link){
 fetch('/static/linguistics/content.json').then(response=>{if(!response.ok)throw new Error('content');return response.json();}).then(data=>{
  const item=core.pickForDate(data.items,new Date());
  if(!item)return;
  document.querySelector('[data-today-ling-title]').textContent='Today: '+item.title;
  document.querySelector('[data-today-ling-prompt]').textContent=item.prompt;
  link.href='/linguistics/?item='+encodeURIComponent(item.id);
  link.setAttribute('aria-label','Open today\'s five-minute linguistics activity: '+item.title);
 }).catch(()=>{});
}
