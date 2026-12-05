// CoinCounter: subir o tomar una foto, comprimirla en el navegador, enviarla y mostrar el resultado.
const LIMITE_MB = 15;
const LADO_MAX = 1600;        // px: el servidor la reduce a 640 × 480; 1600 deja margen y pesa ~300 KB

// Única fuente de datos de las monedas: nombre, valor, diámetro y metal. Los colores de leyenda son los
// tokens --den-* de estilos.css y los de las monedas dibujadas salen de sus mallas (monedas.js).
const DENOMINACIONES = {
  "5c": { nombre: "5 centavos", corto: "5c", valor: 5, mm: 22, metal: "cobre", palabra: "bronce" },
  "10c": { nombre: "10 centavos", corto: "10c", valor: 10, mm: 20, metal: "dorada", palabra: "dorado" },
  "25c": { nombre: "25 centavos", corto: "25c", valor: 25, mm: 25, metal: "dorada", palabra: "dorado" },
  "50c": { nombre: "50 centavos", corto: "50c", valor: 50, mm: 23, metal: "plateada", palabra: "bronce" },
  "1R": { nombre: "1 real", corto: "R$ 1", valor: 100, mm: 27, metal: "bimetálica", palabra: "dorado" },
};
const ORDEN = Object.keys(DENOMINACIONES);
const colorDe = (den) => `var(--den-${den})`;
const METODOS = { yolo: "YOLO", clasico: "visión clásica" };

const $ = (id) => document.getElementById(id);
const herramienta = $("herramienta");
const zona = $("zona");
let respuesta = null;
let metodo = "yolo";

const reales = (c) => "R$\u00a0" + (c / 100).toFixed(2).replace(".", ",");
const monedasTexto = (n) => (n === 1 ? "1 moneda" : `${n} monedas`);
const escapar = (s) => s.replace(/[&<>"]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);

function mostrar(vista) {
  herramienta.dataset.estado = vista;
  herramienta.querySelectorAll("[data-vista]").forEach((el) => { el.hidden = el.dataset.vista !== vista; });
}

function error(titulo, texto) {
  $("titulo-error").textContent = titulo;
  $("texto-error").textContent = texto;
  mostrar("error");
}

const etapa = (nombre, estado) => { herramienta.querySelector(`[data-etapa="${nombre}"]`).dataset.estado = estado; };

// La cámara solo se ofrece en equipos táctiles: en escritorio "capture" abriría el selector de archivos igual
if (window.matchMedia("(pointer: coarse)").matches) $("tomar").hidden = false;
$("elegir").addEventListener("click", () => $("archivo").click());
$("tomar").addEventListener("click", () => $("camara").click());
for (const id of ["archivo", "camara"]) {
  $(id).addEventListener("change", (e) => { if (e.target.files[0]) procesar(e.target.files[0]); e.target.value = ""; });
}

// Arrastrar: la zona cambia de aspecto y de texto mientras el archivo está encima
const tituloZona = $("zona-titulo").textContent;
const encima = (si) => {
  zona.classList.toggle("encima", si);
  $("zona-titulo").textContent = si ? "Suelta la foto para analizarla" : tituloZona;
};
["dragenter", "dragover"].forEach((t) => zona.addEventListener(t, (e) => { e.preventDefault(); encima(true); }));
zona.addEventListener("dragleave", (e) => { if (!zona.contains(e.relatedTarget)) encima(false); });
zona.addEventListener("drop", (e) => {
  e.preventDefault();
  encima(false);
  const f = e.dataTransfer.files[0];
  if (f) procesar(f);
});
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f && herramienta.dataset.estado === "inicio") procesar(f);
});
for (const id of ["otra", "otra-vacia", "reintentar"]) $(id).addEventListener("click", () => mostrar("inicio"));
document.querySelectorAll(".metodo").forEach((b) => b.addEventListener("click", () => { metodo = b.dataset.metodo; pintar(); }));

// Foto de ejemplo del dataset: pasa por el mismo camino que una foto subida (compresión, servidor y modelos)
$("ejemplo").addEventListener("click", async () => {
  try {
    const r = await fetch("/static/img/ejemplo.jpg");
    if (!r.ok) throw new Error();
    procesar(new File([await r.blob()], "foto-de-ejemplo.jpg", { type: "image/jpeg" }));
  } catch {
    error("No se pudo cargar la foto de ejemplo", "Revisa tu conexión e inténtalo otra vez.");
  }
});

async function comprimir(archivo) {
  // createImageBitmap respeta la orientación EXIF del celular; el canvas la "hornea" en el JPEG
  const bmp = await createImageBitmap(archivo, { imageOrientation: "from-image" });
  const escala = Math.min(1, LADO_MAX / Math.max(bmp.width, bmp.height));
  const lienzo = document.createElement("canvas");
  lienzo.width = Math.round(bmp.width * escala);
  lienzo.height = Math.round(bmp.height * escala);
  lienzo.getContext("2d").drawImage(bmp, 0, 0, lienzo.width, lienzo.height);
  bmp.close();
  return new Promise((ok, mal) => lienzo.toBlob((b) => (b ? ok(b) : mal(new Error("toBlob"))), "image/jpeg", 0.9));
}

async function procesar(archivo) {
  if (!archivo.type.startsWith("image/") && !/\.(heic|heif)$/i.test(archivo.name)) {
    return error("Este archivo no es compatible", "No es una imagen. Sube una foto JPG, PNG o WebP.");
  }
  if (archivo.size > LIMITE_MB * 1024 * 1024) {
    return error("La foto es demasiado pesada",
      `Pesa ${(archivo.size / 1048576).toFixed(1).replace(".", ",")} MB y el máximo es ${LIMITE_MB} MB. Tómala con menos resolución o recórtala.`);
  }
  $("nombre-archivo").textContent = `${archivo.name} (${(archivo.size / 1048576).toFixed(1).replace(".", ",")} MB)`;
  $("vista-previa").hidden = true;
  $("texto-lento").hidden = true;
  etapa("preparar", "activo");
  etapa("analizar", "pendiente");
  mostrar("analizando");
  let foto;
  try {
    foto = await comprimir(archivo);
  } catch {
    return error("Este archivo no es compatible",
      "Tu navegador no pudo abrir esta foto. Si es HEIC (iPhone), cámbiala a JPG o usa «Tomar una foto».");
  }
  const previa = URL.createObjectURL(foto);
  $("vista-previa").src = previa;
  $("vista-previa").hidden = false;
  etapa("preparar", "hecho");
  etapa("analizar", "activo");
  const lento = setTimeout(() => { $("texto-lento").hidden = false; }, 6000);
  const datos = new FormData();
  datos.append("foto", foto, "foto.jpg");
  try {
    const r = await fetch("/api/analizar", { method: "POST", body: datos, signal: AbortSignal.timeout(120000) });
    const cuerpo = await r.json().catch(() => ({}));
    if (!r.ok) {
      // 400 y 413: el problema es la foto; el resto, del servidor
      const titulo = r.status === 400 || r.status === 413 ? "Este archivo no es compatible" : "No se pudo analizar la foto";
      return error(titulo, cuerpo.detail || `El servidor respondió con el error ${r.status}. Inténtalo otra vez.`);
    }
    respuesta = cuerpo;
    const src = "data:image/jpeg;base64," + cuerpo.imagen.jpeg_base64;
    if (Object.values(cuerpo.metodos).every((m) => m.cantidad === 0)) {
      $("foto-vacia").src = src;
      return mostrar("vacio");
    }
    metodo = "yolo";
    $("foto-resultado").src = src;
    pintar();
    mostrar("resultado");
  } catch (e) {
    error("No se pudo analizar la foto", e.name === "TimeoutError"
      ? "El servidor tardó demasiado en responder. Inténtalo otra vez en un momento."
      : "No hay conexión con el servidor. Revisa tu internet e inténtalo otra vez.");
  } finally {
    clearTimeout(lento);
    URL.revokeObjectURL(previa);
  }
}

// Cómo se comparan los dos métodos: mismo monto y mismas monedas, mismo monto con otras, o montos distintos
function acuerdo(y, c) {
  if (y.total_centavos !== c.total_centavos) {
    return ["monto", "Los métodos no coinciden",
      `YOLO suma ${reales(y.total_centavos)} y la visión clásica ${reales(c.total_centavos)}. Revisa las marcas en la foto o cuenta a mano.`];
  }
  if (ORDEN.some((k) => y.por_denominacion[k] !== c.por_denominacion[k])) {
    return ["denominaciones", "Mismo monto, distintas monedas",
      "Los dos suman lo mismo, pero no reconocen las mismas denominaciones. Revisa las marcas en la foto."];
  }
  return ["coincide", "Los dos métodos coinciden",
    "Mismo monto y mismas monedas. Es una buena señal, pero no garantiza que el conteo sea correcto: revisa las marcas."];
}

function pintar() {
  const m = respuesta.metodos[metodo];
  document.querySelectorAll(".metodo").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.metodo === metodo)));
  for (const k of ["yolo", "clasico"]) {
    const d = respuesta.metodos[k];
    $(`dato-${k}`).textContent = `${reales(d.total_centavos)}, ${monedasTexto(d.cantidad)}`;
  }

  // YOLO entrega cajas; la visión clásica, círculos (su caja es el cuadrado que envuelve al círculo)
  $("marcas").innerHTML = m.monedas.map(({ clase, caja: [x1, y1, x2, y2] }) => {
    const c = colorDe(clase);
    const forma = metodo === "yolo"
      ? `<rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="3" style="stroke:${c}"/>`
      : `<circle cx="${(x1 + x2) / 2}" cy="${(y1 + y2) / 2}" r="${(x2 - x1) / 2}" style="stroke:${c}"/>`;
    const texto = DENOMINACIONES[clase].corto;
    const ty = y1 > 24 ? y1 - 22 : y2;
    return `<g class="marca-moneda">${forma}<rect class="etiqueta" x="${x1}" y="${ty}" width="${texto.length * 9 + 12}" height="21" rx="3" style="fill:${c}"/>`
      + `<text x="${x1 + 6}" y="${ty + 16}">${texto}</text></g>`;
  }).join("");
  $("leyenda-marcas").textContent = metodo === "yolo"
    ? "Cajas: monedas que detectó YOLO, con el color de su denominación."
    : "Círculos: monedas que detectó la visión clásica, con el color de su denominación.";

  $("total").textContent = reales(m.total_centavos);
  $("cantidad").textContent = m.cantidad;
  $("cantidad-etiqueta").textContent = m.cantidad === 1 ? "moneda" : "monedas";
  $("desglose").innerHTML = ORDEN.map((k) => {
    const n = m.por_denominacion[k];
    return `<tr class="${n ? "" : "cero"}"><td><span class="den"><span class="indicador" style="background:${colorDe(k)}"></span>${DENOMINACIONES[k].nombre}</span></td>`
      + `<td>${n}</td><td>${reales(n * DENOMINACIONES[k].valor)}</td></tr>`;
  }).join("");

  const [tipo, titulo, texto] = acuerdo(respuesta.metodos.yolo, respuesta.metodos.clasico);
  $("acuerdo").dataset.tipo = tipo;
  $("acuerdo-titulo").textContent = titulo;
  $("acuerdo-texto").textContent = texto;
  $("avisos").innerHTML = respuesta.advertencias.map((a) => `<li>${escapar(a)}</li>`).join("");
}

// ---- Cabecera: sombra al bajar y menú plegable en pantallas angostas ---------------------------
const cabecera = document.querySelector(".cabecera");
addEventListener("scroll", () => cabecera.classList.toggle("con-sombra", scrollY > 4), { passive: true });
const menu = $("menu");
const botonMenu = $("menu-boton");
const abrirMenu = (si) => { menu.classList.toggle("abierto", si); botonMenu.setAttribute("aria-expanded", String(si)); };
botonMenu.addEventListener("click", () => abrirMenu(!menu.classList.contains("abierto")));
menu.addEventListener("click", (e) => { if (e.target.closest("a")) abrirMenu(false); });
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && menu.classList.contains("abierto")) { abrirMenu(false); botonMenu.focus(); }
});
matchMedia("(min-width: 861px)").addEventListener("change", () => abrirMenu(false));

// ---- Rendimiento: el gráfico se dibuja leyendo la tabla, que es la única fuente de las cifras --------
$("grafico").innerHTML = [...$("tabla-rendimiento").tBodies[0].rows].map((fila) => {
  const [, yolo, clasico] = [...fila.cells].slice(1).map((td) => td.textContent.trim());
  const barra = (clase, nombre, texto) => {
    const v = parseFloat(texto.replace(",", "."));
    return `<div class="grafico__barra" title="${nombre}: ${texto}"><i class="barra--${clase}" style="--v:${v}"></i>${texto}</div>`;
  };
  return `<div class="grafico__fila"><p>${escapar(fila.cells[0].textContent)}</p><div class="grafico__barras">`
    + barra("yolo", "YOLO", yolo) + barra("clasico", "Visión clásica", clasico) + "</div></div>";
}).join("");

// ---- Moneda animada del hero ------------------------------------------------------------------
// Las mallas (vértices, triángulos, región y color de cada triángulo) vienen precalculadas en
// monedas.js, generadas por herramientas/generar_monedas.py a partir de las monedas de referencia.
// Aquí solo se dibujan y se anima el color de relleno: la geometría no cambia nunca.
const NS = "http://www.w3.org/2000/svg";
const REGIONES = ["aro", "campo", "relieve", "anillo", "filete", "franjas"];
const animationConfig = {
  interval: 300,               // ms entre ciclos
  transitionDuration: 770,     // ms que dura cada cambio de tono
  affectedPolygonRatio: 0.1,   // parte de los triángulos que cambia por ciclo: cada uno, en promedio, cada ~3 s
  maxLightnessVariation: 0.08, // variación máxima de luminosidad (OKLCH) respecto del color base
  enabled: !matchMedia("(prefers-reduced-motion: reduce)").matches,
};

// Color: sRGB <-> OKLab. Cambiar solo L (con a y b fijos) conserva el tono y el croma de OKLCH.
const aLineal = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const aSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
function hexAOklab(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => aLineal(parseInt(hex.slice(i, i + 2), 16) / 255));
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
function oklabAHex([L, a, b]) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return "#" + [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s]
    .map((c) => Math.round(Math.min(1, Math.max(0, aSrgb(Math.max(0, c)))) * 255).toString(16).padStart(2, "0")).join("");
}
// Tonos permitidos de un color: él mismo y cuatro variaciones de luminosidad, siempre respecto del base
function tonosPermitidos(hex, max) {
  const [L, a, b] = hexAOklab(hex);
  return [hex, ...[-1, -0.5, 0.5, 1].map((k) => oklabAHex([Math.min(1, Math.max(0, L + k * max)), a, b]))];
}

// Dibuja una moneda dentro de un contenedor y anima sus triángulos. Devuelve { poligonos, destruir }.
// Capa base: todos los triángulos, quieta. Cada ciclo agrega encima una capa con solo los triángulos
// elegidos, ya en su color nuevo, y la hace aparecer animando su opacidad (lo compone la GPU sin
// repintar); al terminar, el color nuevo pasa a la base y la capa se va. Fundir de un color al otro con
// opacidad es lo mismo que interpolar el relleno, pero el navegador pinta cada triángulo una sola vez.
function crearMoneda(contenedor, den, config = animationConfig) {
  const { v, t, r, c, p } = MALLAS[den];
  const tonos = p.map((hex) => tonosPermitidos(hex, config.maxLightnessVariation));
  const capa = () => {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("viewBox", "0 0 600 600");
    s.setAttribute("aria-hidden", "true");
    return s;
  };
  const base = capa();
  const pintar = (el, col) => {
    el.setAttribute("fill", col);
    el.setAttribute("stroke", col);   // borde del mismo color: tapa la línea clara del antialias entre facetas
  };
  const poligonos = c.map((indice, i) => {
    const points = [t[3 * i], t[3 * i + 1], t[3 * i + 2]].map((k) => [v[2 * k], v[2 * k + 1]]);
    const el = document.createElementNS(NS, "polygon");
    el.setAttribute("points", points.join(" "));
    pintar(el, p[indice]);
    base.appendChild(el);
    return { id: `${den}-${i}`, points, region: REGIONES[r[i]], baseColor: p[indice], currentColor: p[indice],
      allowedColors: tonos[indice], animatable: true, el };
  });
  contenedor.replaceChildren(base);

  let visible = true;
  const observador = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
  observador.observe(contenedor);
  const animables = poligonos.filter((q) => q.animatable);
  const enCambio = new Set();
  const esperas = new Set();
  const ciclo = () => {
    if (!visible || document.hidden) return;
    const lote = [];
    const encima = capa();
    for (let n = Math.ceil(animables.length * config.affectedPolygonRatio); n > 0; n--) {
      const q = animables[Math.floor(Math.random() * animables.length)];
      if (enCambio.has(q)) continue;
      const opciones = q.allowedColors.filter((col) => col !== q.currentColor);
      q.currentColor = opciones[Math.floor(Math.random() * opciones.length)];
      const copia = q.el.cloneNode();
      pintar(copia, q.currentColor);
      encima.appendChild(copia);
      enCambio.add(q);
      lote.push(q);
    }
    contenedor.appendChild(encima);
    encima.animate({ opacity: [0, 1] }, { duration: config.transitionDuration, easing: "ease", fill: "forwards" });
    const espera = setTimeout(() => {                    // el lote terminó: color a la base, fuera la capa
      esperas.delete(espera);
      for (const q of lote) {
        pintar(q.el, q.currentColor);
        enCambio.delete(q);
      }
      encima.remove();
    }, config.transitionDuration);
    esperas.add(espera);
  };
  const reloj = config.enabled ? setInterval(ciclo, config.interval) : null;
  return {
    poligonos,
    destruir() {
      clearInterval(reloj);
      esperas.forEach(clearTimeout);
      observador.disconnect();
    },
  };
}

// Moneda simplificada (selector): dodecágono con un anillo y un abanico de triángulos en dos tonos.
// Los tonos salen de la malla detallada de la misma moneda (aro y campo), así no hay otra paleta que mantener.
function monedaSimple(den) {
  const { r, c, p } = MALLAS[den];
  const tonos = (region) => {
    const cols = c.filter((_, i) => r[i] === region).map((k) => p[k]).sort((a, b) => hexAOklab(a)[0] - hexAOklab(b)[0]);
    return [cols[Math.floor(cols.length * 0.75)], cols[Math.floor(cols.length * 0.3)]];   // [claro, oscuro]
  };
  const [aroClaro, aroOscuro] = tonos(0);
  const [campoClaro, campoOscuro] = tonos(1);
  const punto = (rr, grados) => [50 + rr * Math.cos((grados * Math.PI) / 180), 50 + rr * Math.sin((grados * Math.PI) / 180)].map((x) => x.toFixed(1)).join(",");
  const tri = (a, b, d, col) => `<polygon points="${a} ${b} ${d}" fill="${col}" stroke="${col}" stroke-width="0.5"/>`;
  let s = "";
  for (let i = 0; i < 12; i++) {
    const [f0, f1, d0, d1] = [punto(48, 15 + 30 * i), punto(48, 45 + 30 * i), punto(32, 30 * i), punto(32, 30 * i + 30)];
    s += tri(f0, f1, d1, i % 2 ? aroClaro : aroOscuro) + tri(f0, d1, d0, i % 2 ? aroOscuro : aroClaro);
    s += tri("50,50", d0, d1, Math.floor(i / 3) % 2 ? campoClaro : campoOscuro);
  }
  return `<svg viewBox="0 0 100 100" aria-hidden="true">${s}</svg>`;
}

// Hero: una moneda a la vez; cambia sola cada 5 s salvo que la pausen o elijan una
const contenedorMoneda = $("moneda");
const arte = $("arte");
const palabra = $("palabra");
const quieto = !animationConfig.enabled;
let moneda = null;
let actual = 0;

$("selector").innerHTML = ORDEN.map((den) =>
  `<button type="button" class="selector__moneda" data-den="${den}" aria-pressed="false" aria-label="${DENOMINACIONES[den].nombre}">`
  + `${monedaSimple(den)}<span>${DENOMINACIONES[den].corto}</span></button>`).join("");

function dibujar(den) {
  moneda?.destruir();
  moneda = crearMoneda(contenedorMoneda, den);
  contenedorMoneda.setAttribute("aria-label", `Moneda de ${DENOMINACIONES[den].nombre} dibujada con triángulos`);
  palabra.dataset.color = DENOMINACIONES[den].palabra;
  document.querySelectorAll(".selector__moneda").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.den === den)));
}

function mostrarMoneda(i, conFundido) {
  actual = (i + ORDEN.length) % ORDEN.length;
  if (!conFundido || quieto) return dibujar(ORDEN[actual]);
  arte.classList.add("saliendo");
  setTimeout(() => { dibujar(ORDEN[actual]); arte.classList.remove("saliendo"); }, 450);
}

// El cambio automático se pausa con el mouse o el foco encima, fuera de pantalla o si eligen una moneda
let pausado = false, detenido = quieto, visible = true;
const hero = document.querySelector(".hero");
hero.addEventListener("pointerenter", () => { pausado = true; });
hero.addEventListener("pointerleave", () => { pausado = false; });
hero.addEventListener("focusin", () => { pausado = true; });
hero.addEventListener("focusout", () => { pausado = false; });
new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(hero);
document.querySelectorAll(".selector__moneda").forEach((b) => b.addEventListener("click", () => {
  detenido = true;
  mostrarMoneda(ORDEN.indexOf(b.dataset.den), true);
}));

dibujar(ORDEN[actual]);
setInterval(() => { if (!detenido && !pausado && visible && !document.hidden) mostrarMoneda(actual + 1, true); }, 5000);

// Monedas reconocidas: las mismas mallas del hero, en miniatura, quietas y a escala por su diámetro
$("denominaciones").innerHTML = ORDEN.map((den) => {
  const d = DENOMINACIONES[den];
  return `<li><div class="moneda" data-den="${den}" style="--mm:${d.mm}"></div><strong>${d.nombre}</strong><span>${d.metal}, ${d.mm} mm</span></li>`;
}).join("");
const quietas = { ...animationConfig, enabled: false };
document.querySelectorAll("#denominaciones .moneda").forEach((el) => crearMoneda(el, el.dataset.den, quietas));
