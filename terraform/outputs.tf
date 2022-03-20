output "public_ip" {
  value = aws_instance.ppe_app.public_ip
}

output "public_dns" {
  value = aws_instance.ppe_app.public_dns
}

output "streamlit_url" {
  value = "http://${aws_instance.ppe_app.public_ip}:8501"
}

output "api_url" {
  value = "http://${aws_instance.ppe_app.public_ip}:8000"
}

output "ssh" {
  value = "ssh ubuntu@${aws_instance.ppe_app.public_ip}"
}
