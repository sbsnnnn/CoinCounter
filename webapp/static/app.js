// CoinCounter: subir o tomar una foto, comprimirla en el navegador, enviarla y mostrar el resultado.
const LIMITE_MB = 15;
const LADO_MAX = 1600;        // px: el servidor la reduce a 640 × 480; 1600 deja margen y pesa ~300 KB
const COLORES = { "5c": "#b4643c", "10c": "#c79a2c", "25c": "#8a6d1f", "50c": "#6b7480", "1R": "#08806a" };
const NOMBRES = { "5c": "5 centavos", "10c": "10 centavos", "25c": "25 centavos", "50c": "50 centavos", "1R": "1 real" };
const VALOR = { "5c": 5, "10c": 10, "25c": 25, "50c": 50, "1R": 100 };

const $ = (id) => document.getElementById(id);
const herramienta = $("herramienta");
const zona = $("zona");
let respuesta = null;
let metodo = "yolo";

const reales = (c) => "R$ " + (c / 100).toFixed(2).replace(".", ",");

function mostrar(vista) {
  herramienta.dataset.estado = vista;
  herramienta.querySelectorAll("[data-vista]").forEach((el) => { el.hidden = el.dataset.vista !== vista; });
}

function error(texto) {
  $("texto-error").textContent = texto;
  mostrar("error");
}

// La cámara solo se ofrece en equipos táctiles: en escritorio "capture" abriría el selector de archivos igual
if (window.matchMedia("(pointer: coarse)").matches) $("boton-camara").hidden = false;

for (const id of ["archivo", "camara"]) {
  $(id).addEventListener("change", (e) => { if (e.target.files[0]) procesar(e.target.files[0]); e.target.value = ""; });
}
["dragenter", "dragover"].forEach((t) => zona.addEventListener(t, (e) => { e.preventDefault(); zona.classList.add("encima"); }));
["dragleave", "drop"].forEach((t) => zona.addEventListener(t, (e) => { e.preventDefault(); zona.classList.remove("encima"); }));
zona.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) procesar(f); });
document.addEventListener("paste", (e) => {
  const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
  if (f && herramienta.dataset.estado === "inicio") procesar(f);
});
$("otra").addEventListener("click", () => mostrar("inicio"));
$("reintentar").addEventListener("click", () => mostrar("inicio"));
document.querySelectorAll(".pestana").forEach((b) => b.addEventListener("click", () => { metodo = b.dataset.metodo; pintar(); }));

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
    return error("El archivo no es una imagen. Sube una foto JPG, PNG o WebP.");
  }
  if (archivo.size > LIMITE_MB * 1024 * 1024) {
    return error(`La foto pesa ${(archivo.size / 1048576).toFixed(1)} MB y el máximo es ${LIMITE_MB} MB. Tómala con menos resolución o recórtala.`);
  }
  let foto;
  try {
    foto = await comprimir(archivo);
  } catch {
    return error("Tu navegador no pudo abrir esta foto. Si es HEIC (iPhone), cámbiala a JPG o usa «Tomar una foto».");
  }
  $("vista-previa").src = URL.createObjectURL(foto);
  $("texto-cargando").textContent = "Contando monedas…";
  mostrar("analizando");
  const lento = setTimeout(() => { $("texto-cargando").textContent = "El servidor estaba dormido y está arrancando. Puede tardar hasta un minuto…"; }, 6000);
  const datos = new FormData();
  datos.append("foto", foto, "foto.jpg");
  try {
    const r = await fetch("/api/analizar", { method: "POST", body: datos, signal: AbortSignal.timeout(120000) });
    const cuerpo = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(cuerpo.detail || `El servidor respondió con el error ${r.status}.`);
    respuesta = cuerpo;
    metodo = "yolo";
    $("foto-resultado").src = "data:image/jpeg;base64," + cuerpo.imagen.jpeg_base64;
    pintar();
    mostrar("resultado");
  } catch (e) {
    const msg = e.name === "TimeoutError" ? "El servidor tardó demasiado en responder. Inténtalo otra vez en un momento."
      : e instanceof TypeError ? "No hay conexión con el servidor. Revisa tu internet e inténtalo otra vez."
      : e.message;
    error(msg);
  } finally {
    clearTimeout(lento);
    URL.revokeObjectURL($("vista-previa").src);
  }
}

function pintar() {
  const m = respuesta.metodos[metodo];
  document.querySelectorAll(".pestana").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.metodo === metodo)));

  const svg = $("marcas");
  svg.innerHTML = m.monedas.map(({ clase, caja: [x1, y1, x2, y2] }) => {
    const c = COLORES[clase];
    const ty = y1 > 24 ? y1 - 22 : y2;
    return `<g class="marca-moneda"><rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="4" stroke="${c}"/>`
      + `<rect x="${x1}" y="${ty}" width="${clase.length * 10 + 12}" height="22" rx="3" fill="${c}" stroke="${c}"/>`
      + `<text x="${x1 + 6}" y="${ty + 16}">${clase}</text></g>`;
  }).join("");

  $("total").textContent = reales(m.total_centavos);
  $("cantidad").textContent = m.cantidad === 1 ? "1 moneda" : `${m.cantidad} monedas`;
  $("desglose").innerHTML = Object.entries(m.por_denominacion).map(([k, n]) =>
    `<tr class="${n ? "" : "cero"}"><td><span class="punto" style="background:${COLORES[k]}"></span>${NOMBRES[k]}</td>`
    + `<td>${n}</td><td>${reales(n * VALOR[k])}</td></tr>`).join("");

  const otro = metodo === "yolo" ? "clasico" : "yolo";
  const nombreOtro = otro === "yolo" ? "YOLO" : "el método clásico";
  const t2 = respuesta.metodos[otro].total_centavos;
  const comp = $("comparacion");
  comp.classList.toggle("difiere", t2 !== m.total_centavos);
  comp.textContent = t2 === m.total_centavos
    ? `${nombreOtro[0].toUpperCase() + nombreOtro.slice(1)} da el mismo total.`
    : `${nombreOtro[0].toUpperCase() + nombreOtro.slice(1)} da ${reales(t2)}. Como no coinciden, revisa las marcas en la foto o cuenta a mano.`;
  $("avisos").innerHTML = respuesta.advertencias.map((a) => `<li>${a.replace(/</g, "&lt;")}</li>`).join("");
}

// ---- Cabecera: sombra solo al bajar, para que no corte el hero ------------------------------
const cabecera = document.querySelector(".cabecera");
addEventListener("scroll", () => cabecera.classList.toggle("con-sombra", scrollY > 4), { passive: true });

// ---- Moneda animada del hero: malla de triángulos que titila, una denominación a la vez ------
const PLATA = ["#eceef0", "#d3d8dc", "#bcc2c8", "#a3aab1"];
const MONEDAS = {
  "5c": { nombre: "5 centavos", numero: "5", texto: "#a4522c", cara: ["#e39a70", "#cc7a4e", "#b4643c", "#9a5131"], canto: ["#7d4126", "#66351f"] },
  "10c": { nombre: "10 centavos", numero: "10", texto: "#94700f", cara: ["#f2d273", "#e2bb4c", "#cfa335", "#b58b25"], canto: ["#94711b", "#7b5d15"] },
  "25c": { nombre: "25 centavos", numero: "25", texto: "#7f6420", cara: ["#e3c463", "#ccab46", "#b7953a", "#9c7e2c"], canto: ["#816722", "#6a551c"] },
  "50c": { nombre: "50 centavos", numero: "50", texto: "#5f6770", cara: PLATA, canto: ["#878e95", "#6f767d"] },
  "1R": { nombre: "1 real", numero: "1", texto: null, cara: ["#f2d273", "#e2bb4c", "#cfa335", "#b58b25"], centro: PLATA, canto: ["#94711b", "#7b5d15"] },
};
const ORDEN = Object.keys(MONEDAS);
const svgMoneda = $("moneda");
const arte = $("arte");
const palabra = $("palabra");
const quieto = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NS = "http://www.w3.org/2000/svg";
const CX = 300, CY = 240, RX = 250, RY = 215, CANTO = 42, LADO = 20;
let triangulos = [];   // { el, tonos, min, max }
let actual = 0;

function mascaraNumero(numero) {
  // el número se dibuja achatado, como si estuviera sobre la cara inclinada de la moneda
  const c = document.createElement("canvas");
  c.width = 600; c.height = 540;
  const ctx = c.getContext("2d");
  ctx.setTransform(1, 0, 0, RY / RX, 0, CY * (1 - RY / RX));
  ctx.font = `700 ${numero.length > 1 ? 230 : 270}px Montserrat, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(numero, CX, CY + 12);
  const datos = ctx.getImageData(0, 0, 600, 540).data;
  return (x, y) => datos[(Math.round(y) * 600 + Math.round(x)) * 4 + 3] > 128;
}

function dibujar(den) {
  const m = MONEDAS[den];
  const enNumero = mascaraNumero(m.numero);
  const h = LADO * Math.sqrt(3) / 2;
  const frag = document.createDocumentFragment();
  triangulos = [];
  for (let j = 0; j * h < 540; j++) {
    for (let k = -1; k * LADO / 2 < 600; k++) {
      const x = k * LADO / 2, y = j * h;
      const arriba = (j + k) % 2 === 0;
      const p = arriba ? [[x, y + h], [x + LADO / 2, y], [x + LADO, y + h]] : [[x, y], [x + LADO, y], [x + LADO / 2, y + h]];
      const gx = (p[0][0] + p[1][0] + p[2][0]) / 3, gy = (p[0][1] + p[1][1] + p[2][1]) / 3;
      const rn = Math.hypot((gx - CX) / RX, (gy - CY) / RY);
      let tonos, min, max;
      if (rn <= 1) {
        tonos = m.centro && rn < 0.62 ? m.centro : m.cara;
        const luz = -((gx - CX) / RX + (gy - CY) / RY) / 2;          // más claro arriba a la izquierda
        if (enNumero(gx, gy)) { min = 3; max = 3; }                     // número en relieve
        else if (rn > 0.9) { min = 2; max = 3; }                        // borde de la cara
        else { min = 0; max = 1; if (luz < -0.3) max = 2; }
      } else if (gy > CY && Math.hypot((gx - CX) / RX, (gy - CY - CANTO) / RY) <= 1) {
        tonos = m.canto; min = 0; max = 1;
      } else continue;
      const el = document.createElementNS(NS, "polygon");
      el.setAttribute("points", p.map((q) => q.join(",")).join(" "));
      const t = { el, tonos, min, max };
      pintarTriangulo(t);
      triangulos.push(t);
      frag.appendChild(el);
    }
  }
  svgMoneda.replaceChildren(frag);
  svgMoneda.setAttribute("aria-label", `Moneda de ${m.nombre} dibujada con triángulos`);
  $("moneda-nombre").textContent = m.nombre;
  palabra.classList.toggle("bimetal", !m.texto);
  palabra.style.color = m.texto || "";
  document.querySelectorAll(".selector__moneda").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.den === den)));
}

function pintarTriangulo(t) {
  const c = t.tonos[t.min + Math.floor(Math.random() * (t.max - t.min + 1))];
  t.el.setAttribute("fill", c);
  t.el.setAttribute("stroke", c);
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

document.fonts.ready.then(() => {
  dibujar(ORDEN[actual]);
  if (quieto) return;
  setInterval(() => {                                   // titileo: unos pocos triángulos cambian de tono
    if (!visible || document.hidden) return;
    for (let n = Math.ceil(triangulos.length * 0.025); n > 0; n--) pintarTriangulo(triangulos[Math.floor(Math.random() * triangulos.length)]);
  }, 90);
  setInterval(() => { if (!detenido && !pausado && visible && !document.hidden) mostrarMoneda(actual + 1, true); }, 4500);
});
