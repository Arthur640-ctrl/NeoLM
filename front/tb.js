const API_URL = "http://127.0.0.1:8700"

const loadModelButton = document.querySelector(
    ".tb_load_model_button"
)

const loadModelModal = document.getElementById(
    "tb_load_model_modal"
)

const loadModelClose = document.getElementById(
    "tb_load_model_close"
)

const loadModelCancel = document.getElementById(
    "tb_load_model_cancel"
)

const loadModelConfirm = document.getElementById(
    "tb_load_model_confirm"
)

const modelSelect = document.getElementById(
    "tb_model_select"
)

const modelPathInput = document.getElementById(
    "tb_model_path"
)

const tokenizerPathInput = document.getElementById(
    "tb_tokenizer_path"
)

function openLoadModelModal() {

    loadModelModal.classList.add("active")

    loadAvailableModels()
}


function closeLoadModelModal() {
    loadModelModal.classList.remove("active")
}

function updateLoadButtonState() {

    const modelSelected =
        modelSelect.value.trim() !== ""

    const modelPath =
        modelPathInput.value.trim() !== ""

    const tokenizerPath =
        tokenizerPathInput.value.trim() !== ""

    loadModelConfirm.disabled = !(
        modelSelected &&
        modelPath &&
        tokenizerPath
    )
}

async function loadAvailableModels() {

    modelSelect.innerHTML = `
        <option value="">
            Chargement...
        </option>
    `

    modelSelect.disabled = true
    loadModelConfirm.disabled = true

    try {

        const response = await fetch(
            `${API_URL}/model/ids`
        )

        if (!response.ok) {
            throw new Error(
                "Impossible de récupérer les modèles."
            )
        }

        const models = await response.json()

        modelSelect.innerHTML = ""

        if (models.length === 0) {

            modelSelect.innerHTML = `
                <option value="">
                    Aucun modèle disponible
                </option>
            `

            return
        }

        for (const model of models) {

            const option = document.createElement("option")

            option.value = model
            option.textContent = model

            modelSelect.appendChild(option)
        }

        modelSelect.disabled = false

        updateLoadButtonState()

    } catch (error) {

        console.error(error)

        modelSelect.innerHTML = `
            <option value="">
                Erreur lors du chargement
            </option>
        `
    }
}

async function getLoadedModels() {

    const response = await fetch(
        `${API_URL}/models`
    )

    if (!response.ok) {
        throw new Error(
            "Impossible de récupérer les modèles chargés."
        )
    }

    return await response.json()
}


function displayLoadedModels(models) {

    const list = document.getElementById(
        "tb_models_loaded_list"
    )

    const count = document.getElementById(
        "tb_models_count"
    )

    list.innerHTML = ""

    count.textContent =
        `${models.length} modèle${models.length > 1 ? "s" : ""}`


    if (models.length === 0) {

        list.innerHTML = `
            <div class="tb_no_models">
                Aucun modèle chargé.
            </div>
        `

        return
    }


    for (const model of models) {

        const modelElement =
            document.createElement("div")

        modelElement.className =
            "tb_loaded_model"


        modelElement.innerHTML = `
            <div class="tb_loaded_model_info">

                <div class="tb_model_identity">

                    <span class="tb_model_id">
                        ${model.instance_id}
                    </span>

                    <span class="tb_model_version">
                        ${model.model_id}
                    </span>

                </div>

            </div>

            <div class="tb_model_ready">
                READY
            </div>
        `


        list.appendChild(modelElement)
    }
}

loadModelButton.addEventListener(
    "click",
    openLoadModelModal
)

loadModelClose.addEventListener(
    "click",
    closeLoadModelModal
)

loadModelCancel.addEventListener(
    "click",
    closeLoadModelModal
)

modelSelect.addEventListener(
    "change",
    updateLoadButtonState
)

modelPathInput.addEventListener(
    "input",
    updateLoadButtonState
)

tokenizerPathInput.addEventListener(
    "input",
    updateLoadButtonState
)


// Cliquer sur le fond ferme la popup

loadModelModal.addEventListener(
    "click",
    (event) => {

        if (event.target === loadModelModal) {
            closeLoadModelModal()
        }

    }
)


// Échap ferme la popup

document.addEventListener(
    "keydown",
    (event) => {

        if (event.key === "Escape") {
            closeLoadModelModal()
        }

    }
)

loadModelConfirm.addEventListener(
    "click",
    async () => {

        const modelId = modelSelect.value.trim()
        const modelPath = modelPathInput.value.trim()
        const tokenizerPath = tokenizerPathInput.value.trim()


        if (
            !modelId ||
            !modelPath ||
            !tokenizerPath
        ) {
            return
        }


        console.log(
            "Chargement du modèle :",
            modelId
        )

        console.log(
            "Checkpoint :",
            modelPath
        )

        console.log(
            "Tokenizer :",
            tokenizerPath
        )


        loadModelConfirm.disabled = true
        loadModelConfirm.textContent = "Chargement..."


        try {

            const params = new URLSearchParams({

                model_id: modelId,

                model_path: modelPath,

                tokenizer_path: tokenizerPath

            })


            const response = await fetch(
                `${API_URL}/model/load?${params}`,
                {
                    method: "POST"
                }
            )


            const data = await response.json()


            if (!response.ok) {

                throw new Error(
                    data.detail ||
                    "Impossible de charger le modèle."
                )

            }


            console.log(
                "Modèle chargé :",
                data
            )


            closeLoadModelModal()


            const models = await getLoadedModels()

            displayLoadedModels(models)


        } catch (error) {

            console.error(error)

            alert(error.message)

        } finally {

            loadModelConfirm.disabled = false
            loadModelConfirm.textContent = "Charger"

        }

    }
)

// INIT

async function initializeDashboard() {

    const models = await getLoadedModels()

    displayLoadedModels(models)
}

initializeDashboard()