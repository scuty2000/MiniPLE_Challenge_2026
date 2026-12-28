<!-- Sapienza logo uses the root-absolute public path so it resolves on nested routes (e.g. /export/:no)
     as well as when dist/ is served from its root over HTTP.
     Footer shown only for decks that set `hlcFooter: <text>` in the headmatter; hidden on cover/section/end slides -->
<template>
  <footer
    v-if="$slidev.configs.hlcFooter && !['cover', 'section', 'end'].includes($nav.currentLayout)"
    class="hlc-footer"
  >
    <img :src="'/sapienza-logo.png'" alt="Sapienza Università di Roma" class="f-sap">
    <span class="f-txt">{{ $slidev.configs.hlcFooter }}</span>
    <span class="f-num">{{ $nav.currentPage }}</span>
  </footer>
</template>

<style>
/* footer geometry: Sapienza logo at x 44.1 (h 22), track text at x 190, page number right-aligned */
.hlc-footer {
  position: absolute; left: 0; right: 0; bottom: 0; height: 40.4px;
  background: #06110a; color: #8fb39a; font-size: 11.2px;
}
.hlc-footer > * { position: absolute; top: 50%; transform: translateY(-50%); }
.hlc-footer .f-sap { left: 44.1px; height: 22px; }
.hlc-footer .f-txt { left: 190px; }
.hlc-footer .f-num { right: 44px; }
</style>
