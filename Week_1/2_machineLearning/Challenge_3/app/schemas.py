from pydantic import BaseModel, Field, ConfigDict

class StudentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study_hours: float = Field(
        ..., 
        ge=0,
        le=24,
        description="Daily study hours"
    )

    sleep_hours: float = Field(
        ...,
        ge=0,
        le=24,
        description="Daily sleep hours"
    )


class PredictionResponse(BaseModel):

    predicted_marks : float
    message : str
