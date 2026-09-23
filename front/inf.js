MODELS = []

// Vars Window_1
var w1_instance = ""
var w1_step = 10
var w1_temperature = 0.8
var w1_topk = 10

const w1_instance_input = document.getElementById("w1_instance_input")
const w1_step_input = document.getElementById("w1_step_input")
const w1_editor = document.getElementById("w1_editor")
const w1_generate_button = document.getElementById("w1_generate_button")
const w1_temperature_input = document.getElementById("w1_temperature_input")
const w1_temperature_display = document.getElementById("w1_temperature_display")
const w1_topk_input = document.getElementById("w1_topk_input")
const w1_reset_button = document.getElementById("w1_reset_button")

// Vars Window_2
var w2_instance = ""
var w2_step = 10
var w2_temperature = 0.8
var w2_topk = 10

const w2_instance_input = document.getElementById("w2_instance_input")
const w2_step_input = document.getElementById("w2_step_input")
const w2_editor = document.getElementById("w2_editor")
const w2_generate_button = document.getElementById("w2_generate_button")
const w2_temperature_input = document.getElementById("w2_temperature_input")
const w2_temperature_display = document.getElementById("w2_temperature_display")
const w2_topk_input = document.getElementById("w2_topk_input")
const w2_reset_button = document.getElementById("w2_reset_button")

// Functions Window_1

async function w1_load() {
    const step_input = document.getElementById("")
    const instance_select = document.getElementById("w1_instance_input")

    instance_select.innerHTML = ''

    if (MODELS.length == 0) {
        instance_select.innerHTML = `<option value="">Aucun modèle chargé</option>`
    }

    MODELS.forEach(instance => {
        instance_select.innerHTML += `<option value="${instance.instance_id}">${instance.model_id} - ${instance.instance_id}</option>`
    })

    console.log(MODELS)
}

// Functions Window_2

async function w2_load() {

    const instance_select =
        document.getElementById("w2_instance_input")

    instance_select.innerHTML = ""


    if (MODELS.length === 0) {

        instance_select.innerHTML = `
            <option value="">
                Aucun modèle chargé
            </option>
        `

        return
    }


    MODELS.forEach(instance => {

        instance_select.innerHTML += `
            <option value="${instance.instance_id}">
                ${instance.model_id} - ${instance.instance_id}
            </option>
        `

    })
}

// Trigger Window_1

w1_generate_button.addEventListener("click", async () => {
    const response = await generate_model(w1_instance_input.value, w1_step_input.value, w1_temperature_input.value, w1_topk_input.value, w1_editor.textContent)
    w1_editor.textContent += response.output.output_tokens_decoded
})

w1_temperature_input.addEventListener("change", () => {
    w1_temperature_display.textContent  = w1_temperature_input.value
})

w1_reset_button.addEventListener("click", () => {
    w1_editor.textContent = ""
})

// Trigger Window_2

w2_generate_button.addEventListener(
    "click",
    async () => {

        const response = await generate_model(
            w2_instance_input.value,
            w2_step_input.value,
            w2_temperature_input.value,
            w2_topk_input.value,
            w2_editor.textContent
        )


        w2_editor.textContent += response.output.output_tokens_decoded
    }
)

w2_temperature_input.addEventListener("input", () => {
        w2_temperature_display.textContent = w2_temperature_input.value
    }
)

w2_reset_button.addEventListener(
    "click",
    () => {

        w2_editor.textContent = ""

    }
)

// GLOBALS FUNCTIONS

async function get_models_loaded() {
    const response = await fetch(
        `${API_URL}/models`
    )

    if (!response.ok) {
        throw new Error(
            "Impossible de récupérer les modèles."
        )
    }

    const models = await response.json()

    return models
}

async function load_inference() {

    MODELS = await get_models_loaded()

    await w1_load()
    await w2_load()
}

async function generate_model(
    instance_id,
    steps,
    temperature,
    topk,
    input
) {

    const params = new URLSearchParams({
        instance_id: instance_id,
        steps: steps,
        temperature: temperature,
        topk: topk,
        input: input
    })


    const response = await fetch(
        `${API_URL}/model/generate?${params.toString()}`,
        {
            method: "POST"
        }
    )


    if (!response.ok) {

        const error = await response.json()

        throw new Error(
            error.detail ||
            "Erreur pendant la génération."
        )
    }


    const result =
        await response.json()

    return result
}

load_inference()