# Top comment with } and (
// Line comment with [
/* Block comment
   with multiple lines and braces } */
terraform {
  required_version = ">= 1.0"
}

resource "aws_instance" "web" {
  ami = "ami-1234"
  count = 3
  enabled = true
  tags = {
    Name = "web"
    Ports = [80, 443]
  }
  lifecycle {
    create_before_destroy = true
  }
}

items = [
  { name = "a", values = [1, 2] },
  { name = "b", active = false }
]

template = <<-EOT
  Hello ${name}!
  Expression ${foo(bar["x"], (1 + 2))}
  brackets ) ] } stay in template
EOT

quoted = "paren ${(a + b) * c} and )]"
