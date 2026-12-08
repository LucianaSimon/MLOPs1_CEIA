from pydantic import BaseModel, Field


class PassengerInput(BaseModel):
    id: int
    gender: str
    customer_type: str
    age: int
    type_of_travel: str
    travel_class: str = Field(alias="class")
    flight_distance: int
    inflight_wifi_service: int
    departure_arrival_time_convenient: int
    ease_of_online_booking: int
    gate_location: int
    food_and_drink: int
    online_boarding: int
    seat_comfort: int
    inflight_entertainment: int
    on_board_service: int
    leg_room_service: int
    baggage_handling: int
    checkin_service: int
    inflight_service: int
    cleanliness: int
    departure_delay_in_minutes: int
    arrival_delay_in_minutes: float | None

class PredictionOutput(BaseModel):
    id: int
    predicted_satisfaction: str
    model_version: int