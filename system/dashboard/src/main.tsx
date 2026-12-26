import React from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/archivo/wdth.css'
import './explorer/styles.css'
import { App } from './explorer/App'
import { Inspector } from './explorer/Inspector'

const page = new URLSearchParams(location.search).get('view')
createRoot(document.getElementById('root')!).render(page === 'inspector' ? <Inspector /> : <App />)
