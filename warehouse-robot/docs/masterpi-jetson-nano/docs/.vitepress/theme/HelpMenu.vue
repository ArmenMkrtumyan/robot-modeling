<script setup>
import { ref, watch } from 'vue'
import { useRoute, withBase } from 'vitepress'

const menu = ref(null)
const summary = ref(null)
const route = useRoute()
const chapterRoot = '/projects/MasterPi/en/latest/docs/'
const links = [
  ['Power and UART wiring', '1.getting_ready.html#power-on'],
  ['First test and troubleshooting', '2.getting_started_with_play.html#first-hardware-tests'],
  ['Download examples and find sources', '12_resources_download.html'],
]

function closeMenu() {
  if (menu.value?.open) menu.value.open = false
}

function closeAndFocus() {
  closeMenu()
  summary.value?.focus()
}

watch(() => route.path, closeMenu)
</script>

<template>
  <details ref="menu" class="local-help" @keydown.esc.stop="closeAndFocus">
    <summary ref="summary">
      <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M20.5 11.5a8.5 8.5 0 0 1-8.5 8.5 9 9 0 0 1-3.4-.7L3.5 21l1.7-5.1a9 9 0 0 1-.7-3.4A8.5 8.5 0 0 1 13 4a8.5 8.5 0 0 1 7.5 7.5Z"/>
      </svg>
      Help
    </summary>
    <nav aria-label="Guide help" class="local-help-panel">
      <p>Guide help</p>
      <a v-for="[label, path] in links" :key="path" :href="withBase(chapterRoot + path)" @click="closeMenu">{{ label }}</a>
    </nav>
  </details>
</template>
