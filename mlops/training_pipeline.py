"""Azure ML training pipeline definition for Visual Inspection Copilot."""

from azure.ai.ml import Input, MLClient, command
from azure.ai.ml.dsl import pipeline
from azure.ai.ml.entities import BuildContext, Environment
from azure.identity import DefaultAzureCredential


def get_ml_client(
    subscription_id: str,
    resource_group: str = "rg-inspection-dev",
    workspace: str = "mlw-inspection-dev",
) -> MLClient:
    return MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace,
    )


def register_environment(ml_client: MLClient) -> Environment:
    env = Environment(
        name="inspection-training-env",
        description="PatchCore / PaDiM training environment",
        build=BuildContext(path="./docker/training"),
        tags={"project": "inspection-copilot"},
    )
    return ml_client.environments.create_or_update(env)


# ── Pipeline components ─────────────────────────────────────────────

train_component = command(
    name="train_patchcore",
    display_name="Train PatchCore Model",
    inputs={
        "data_path": Input(type="uri_folder"),
        "category": Input(type="string"),
        "backbone": Input(type="string", default="wide_resnet50_2"),
        "coreset_ratio": Input(type="number", default=0.1),
    },
    outputs={
        "model_output": Input(type="uri_folder"),
        "metrics_output": Input(type="uri_file"),
    },
    code="./src",
    command=(
        "python train.py"
        " --data_path ${{inputs.data_path}}"
        " --category ${{inputs.category}}"
        " --backbone ${{inputs.backbone}}"
        " --coreset_ratio ${{inputs.coreset_ratio}}"
        " --output_dir ${{outputs.model_output}}"
        " --metrics_file ${{outputs.metrics_output}}"
    ),
    environment="inspection-training-env@latest",
    compute="gpu-cluster",
)

eval_component = command(
    name="evaluate_model",
    display_name="Evaluate Anomaly Detection Model",
    inputs={
        "model_path": Input(type="uri_folder"),
        "test_data": Input(type="uri_folder"),
        "category": Input(type="string"),
    },
    outputs={
        "evaluation_report": Input(type="uri_file"),
    },
    code="./src",
    command=(
        "python evaluate.py"
        " --model_path ${{inputs.model_path}}"
        " --test_data ${{inputs.test_data}}"
        " --category ${{inputs.category}}"
        " --report_file ${{outputs.evaluation_report}}"
    ),
    environment="inspection-training-env@latest",
    compute="gpu-cluster",
)

register_component = command(
    name="register_model",
    display_name="Register Model to Registry",
    inputs={
        "model_path": Input(type="uri_folder"),
        "evaluation_report": Input(type="uri_file"),
        "model_name": Input(type="string"),
    },
    code="./src",
    command=(
        "python register_model.py"
        " --model_path ${{inputs.model_path}}"
        " --evaluation_report ${{inputs.evaluation_report}}"
        " --model_name ${{inputs.model_name}}"
    ),
    environment="inspection-training-env@latest",
    compute="cpu-cluster",
)


# ── Pipeline definition ─────────────────────────────────────────────

@pipeline(
    name="inspection_training_pipeline",
    description="End-to-end training pipeline for Visual Inspection Copilot",
)
def training_pipeline(
    data_path: Input,
    category: str,
    backbone: str = "wide_resnet50_2",
    coreset_ratio: float = 0.1,
    model_name: str = "inspection-patchcore",
):
    train_step = train_component(
        data_path=data_path,
        category=category,
        backbone=backbone,
        coreset_ratio=coreset_ratio,
    )
    eval_step = eval_component(
        model_path=train_step.outputs.model_output,
        test_data=data_path,
        category=category,
    )
    register_component(
        model_path=train_step.outputs.model_output,
        evaluation_report=eval_step.outputs.evaluation_report,
        model_name=model_name,
    )
    return {
        "model": train_step.outputs.model_output,
        "metrics": train_step.outputs.metrics_output,
        "evaluation": eval_step.outputs.evaluation_report,
    }


def run_pipeline(ml_client: MLClient, category: str):
    job = training_pipeline(
        data_path=Input(
            type="uri_folder",
            path="azureml://datastores/mvtec_data/paths/mvtec_anomaly_detection",
        ),
        category=category,
        model_name=f"inspection-patchcore-{category}",
    )
    submitted = ml_client.jobs.create_or_update(job, experiment_name="inspection-training")
    print(f"Pipeline submitted: {submitted.name}")
    print(f"Studio URL: {submitted.studio_url}")
    return submitted
